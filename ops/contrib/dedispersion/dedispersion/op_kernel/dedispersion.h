/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef DEDISPERSION_OP_KERNEL_H
#define DEDISPERSION_OP_KERNEL_H

#include "kernel_operator.h"
#include "../tiling/dedispersion_tiling_data.h"

namespace Dedisperse {
using namespace AscendC;

constexpr uint32_t ALIGN_F = 8; // 32B / sizeof(float)
constexpr uint32_t QUEUE_DEPTH = 2;
// 向量指令分块长度: 规避单条指令处理超长范围时的边界风险, 1024 元素/32B 对齐
constexpr uint32_t VEC_CHUNK = 1024;

/**
 * 非相干去色散 (delay-and-sum)
 *   out[d, t] = sum_i data[i, t + off(d, i)],  仅累加 0 <= t + off < nT 的部分
 *   off(d, i) = trunc(4.15e3 * dm[d] * (1/f_i^2 - 1/f_ref^2) / timeReso / downTimeRate)
 *
 * 切分: 输出按 (DM 组 × 时间片) 二维切, 由 nDmTiles*nTTiles 个 tile 组成,
 *       blockDim 个核按 grid-stride 消费, 同组 tile 共用同一段 data 提高 L2 复用。
 */
class Dedispersion {
public:
    __aicore__ inline void Init(GM_ADDR data, GM_ADDR freq, GM_ADDR dm, GM_ADDR out,
                                const AsdSip::DedispersionTilingData* t)
    {
        dataGm_.SetGlobalBuffer((__gm__ float*)data);
        freqGm_.SetGlobalBuffer((__gm__ float*)freq);
        dmGm_.SetGlobalBuffer((__gm__ float*)dm);
        outGm_.SetGlobalBuffer((__gm__ float*)out);

        nF_ = t->nF;
        nT_ = t->nT;
        nDm_ = t->nDm;
        timeReso_ = t->timeReso;
        downTimeRate_ = (t->downTimeRate <= 0.0f) ? 1.0f : t->downTimeRate;
        nTile_ = (t->nTile == 0u) ? t->nT : t->nTile;
        nTTiles_ = (t->nTTiles == 0u) ? 1u : t->nTTiles;
        nDmPerBlk_ = (t->nDmPerBlk == 0u) ? 1u : t->nDmPerBlk;
        nDmTiles_ = (t->nDmTiles == 0u) ? 1u : t->nDmTiles;

        // tiling 未就绪(全 0)时直接退出: 否则 fref_ 的标量读会越界 -> 向量核异常(507035)
        if (nF_ == 0u || nT_ == 0u || nDm_ == 0u) {
            return;
        }
        // 参考通道 = 最高频通道; 偏移为 0 的通道
        fref_ = freqGm_.GetValue(static_cast<int64_t>(nF_ - 1));

        // +2*ALIGN_F: DataCopyPad 的 32B 对齐读写可能越过有效长度, 留一段余量避免 UB 越界
        const uint32_t accSlots = RoundUpAlign(nTile_ + ALIGN_F) + ALIGN_F * 2u;
        pipe_.InitBuffer(bufAcc_, accSlots * static_cast<uint32_t>(sizeof(float)));
        pipe_.InitBuffer(bufIn_, accSlots * static_cast<uint32_t>(sizeof(float)));
        in_ = bufIn_.Get<float>();
        pipe_.InitBuffer(bufHead_, ALIGN_F * static_cast<uint32_t>(sizeof(float)));
        acc_ = bufAcc_.Get<float>();
        headBuf_ = bufHead_.Get<float>();
    }

    __aicore__ inline void Process()
    {
        const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t nBlk = static_cast<uint32_t>(GetBlockNum());
        const uint32_t totalTiles = nDmTiles_ * nTTiles_;

        // grid-stride: tile 少于核数时部分核空闲(极小 shape), 多于核数时自动排队
        for (uint32_t tile = blk; tile < totalTiles; tile += nBlk) {
            const uint32_t dg = tile / nTTiles_;
            const uint32_t tt = tile - dg * nTTiles_;
            const uint32_t d0 = dg * nDmPerBlk_;
            uint32_t d1 = d0 + nDmPerBlk_;
            if (d1 > nDm_) {
                d1 = nDm_;
            }
            if (d0 >= nDm_) {
                continue;
            }
            const uint32_t t0 = tt * nTile_;
            if (t0 >= nT_) {
                continue;
            }
            uint32_t tLen = nT_ - t0;
            if (tLen > nTile_) {
                tLen = nTile_;
            }
            for (uint32_t d = d0; d < d1; ++d) {
                ProcessOneDm(d, t0, tLen);
            }
        }
    }

private:
    __aicore__ inline static uint32_t RoundUpAlign(uint32_t n) { return (n + ALIGN_F - 1u) / ALIGN_F * ALIGN_F; }

    __aicore__ inline void ProcessOneDm(uint32_t d, uint32_t t0, uint32_t tLen)
    {
        const uint32_t accElems = RoundUpAlign(tLen + ALIGN_F);
        pipe_barrier(PIPE_ALL);
        for (uint32_t off0 = 0; off0 < accElems; off0 += VEC_CHUNK) {
            const uint32_t n0 = (accElems - off0 < VEC_CHUNK) ? (accElems - off0) : VEC_CHUNK;
            Duplicate(acc_[off0], 0.0f, n0);
        }

        const float dmv = dmGm_.GetValue(static_cast<int64_t>(d));
        // 常数项每个 DM 只算一次
        const float kDm = 4.15e3f * dmv / timeReso_ / downTimeRate_;

        for (uint32_t i = 0; i < nF_; ++i) {
            const float f = freqGm_.GetValue(static_cast<int64_t>(i));
            // 数值稳定的等价形式: 1/f^2 - 1/fref^2 = (fref-f)(fref+f) / (f^2 * fref^2)
            // 直接相减在 f 接近 fref 时是 fp32 抵消型减法, 相对误差可达 1e-5;
            // 大 dm(偏移上万)时会整体错 1 个采样点(A2 实测 dm>=2e5 时与 fp64 参考差到 4.08,
            // 而 dm<=2e4 时只有 1e-5 量级)。
            const float num = (fref_ - f) * (fref_ + f);
            const float den = f * f * fref_ * fref_;
            if (!(den > 0.0f)) {
                // den = f^2 * f_ref^2 恒非负, 仅当 f 或 f_ref 为 0/NaN(或乘积在 fp32
                // 下溢为 0)时 den 非正, 此时偏移无定义, 跳过该通道继续累加; f_ref 为
                // 0/NaN 时所有通道均被跳过, 输出整体为全零。f 或 f_ref 为负值时 den
                // 仍为正, 不会被跳过, 会按错误偏移参与累加、静默输出错误结果;
                // 宿主入口不校验 freq 取值, 正值性约束由 API 文档约束说明约定。
                continue;
            }
            const float rawOff = kDm * num / den;
            // 偏移超出 ±nT 时该通道在本时间片内必然整段被裁剪, 直接跳过;
            // 同时避免 inf/超大值转 int32 的未定义行为。
            // uint32 -> float 在 aicore 上不允许直接转换, 先取有符号再转浮点
            const float outOfRange = static_cast<float>(static_cast<int32_t>(nT_));
            if (!(rawOff < outOfRange) || !(rawOff > -outOfRange)) {
                continue;
            }
            const int32_t off = static_cast<int32_t>(rawOff);

            // 输出 t = t0+u 需要 data[t0+u+off], 有效当 0 <= t0+u+off < nT
            const int32_t rel = static_cast<int32_t>(t0) + off;
            const int32_t tLenI = static_cast<int32_t>(tLen);
            int32_t start = (rel < 0) ? (-rel) : 0;
            int32_t end = static_cast<int32_t>(nT_) - rel;
            if (end > tLenI) {
                end = tLenI;
            }
            if (end <= start) {
                continue; // 该通道在这个时间片内整段越界
            }
            const uint32_t len = static_cast<uint32_t>(end - start);
            const int64_t srcBase = static_cast<int64_t>(i) * static_cast<int64_t>(nT_) + static_cast<int64_t>(rel) +
                                    static_cast<int64_t>(start);

            // 目标起点不是 8 的倍数时: 头部 <=7 个走标量, 其余把 GM 源起点同样后移 h,
            // 使 UB 内 src/dst 同时满足 32B 对齐(向量 Add 要求)。
            const uint32_t h = (ALIGN_F - (static_cast<uint32_t>(start) % ALIGN_F)) % ALIGN_F;
            if (h >= len) {
                ScalarAdd(static_cast<uint32_t>(start), len, srcBase);
                continue;
            }
            if (h > 0u) {
                ScalarAdd(static_cast<uint32_t>(start), h, srcBase);
            }
            const uint32_t mlen = len - h;

            DataCopyExtParams cpIn{1, static_cast<uint32_t>(mlen * sizeof(float)), 0, 0, 0};
            DataCopyPad(in_, dataGm_[srcBase + static_cast<int64_t>(h)], cpIn, padIn_);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            // Add 的长度必须用真实 mlen: DataCopyPad 补到 32B 的尾档在真机上不保证为 0
            {
                const uint32_t dstBase = static_cast<uint32_t>(start) + h;
                for (uint32_t off1 = 0; off1 < mlen; off1 += VEC_CHUNK) {
                    const uint32_t n1 = (mlen - off1 < VEC_CHUNK) ? (mlen - off1) : VEC_CHUNK;
                    Add(acc_[dstBase + off1], acc_[dstBase + off1], in_[off1], n1);
                }
            }
            // 向量读完 in_ 才允许下一轮 DMA 覆盖
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        }

        // acc -> out[d, t0 : t0+tLen]
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopyExtParams cpOut{1, static_cast<uint32_t>(tLen * sizeof(float)), 0, 0, 0};
        DataCopyPad(outGm_[static_cast<int64_t>(d) * static_cast<int64_t>(nT_) + static_cast<int64_t>(t0)], acc_,
                    cpOut);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        // 全流水线栅栏: 确保本次 tile 的所有搬运/计算都收口后再进入下一个 tile
        pipe_barrier(PIPE_ALL);
    }

    // 头部 cnt(<=ALIGN_F) 个元素: GM -> UB -> 标量累加
    __aicore__ inline void ScalarAdd(uint32_t dstStart, uint32_t cnt, int64_t srcBase)
    {
        if (cnt == 0u) {
            return;
        }
        DataCopyExtParams cpH{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
        DataCopyPad(headBuf_, dataGm_[srcBase], cpH, padIn_);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        // 向量口可能正在写 acc, 标量口改它之前要 V->S 同步
        SetFlag<HardEvent::V_S>(EVENT_ID5);
        WaitFlag<HardEvent::V_S>(EVENT_ID5);
        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t idx = dstStart + k;
            acc_.SetValue(idx, acc_.GetValue(idx) + headBuf_.GetValue(k));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID5);
        WaitFlag<HardEvent::S_V>(EVENT_ID5);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> bufAcc_;
    TBuf<TPosition::VECCALC> bufHead_;
    TBuf<TPosition::VECCALC> bufIn_;
    GlobalTensor<float> dataGm_;
    GlobalTensor<float> freqGm_;
    GlobalTensor<float> dmGm_;
    GlobalTensor<float> outGm_;
    LocalTensor<float> acc_;
    LocalTensor<float> in_;
    LocalTensor<float> headBuf_;
    DataCopyPadExtParams<float> padIn_{true, 0, 0, 0.0f};

    uint32_t nF_{0};
    uint32_t nT_{0};
    uint32_t nDm_{0};
    uint32_t nTile_{0};
    uint32_t nTTiles_{1};
    uint32_t nDmPerBlk_{1};
    uint32_t nDmTiles_{1};
    float timeReso_{1.0f};
    float downTimeRate_{1.0f};
    float fref_{0.0f};
};
} // namespace Dedisperse
#endif // DEDISPERSION_OP_KERNEL_H
