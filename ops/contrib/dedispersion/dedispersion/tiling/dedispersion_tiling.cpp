/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "dedispersion_tiling.h"
#include "dedispersion_tiling_data.h"
#include "mki/utils/platform/platform_info.h"
#include "utils/assert.h"
#include "log/log.h"
#include "dedispersion.h"

namespace AsdSip {
using namespace Mki;

namespace {
constexpr uint32_t ALIGN_F = 8;                 // 32B / sizeof(float)
constexpr uint32_t QUEUE_DEPTH = 2;             // kernel 侧输入队列深度
constexpr uint64_t UB_RESERVE = 8ULL * 1024ULL; // 留给栈/系统预留
constexpr uint32_t MIN_TILE = 128;              // 时间片下限, 再小 DMA 固定开销吃掉收益
constexpr int64_t NUM_TWO = 2;
} // namespace

AsdSip::AspbStatus DedispersionTiling(const LaunchParam& launchParam, KernelInfo& kernelInfo)
{
    DedispersionTilingData* tiling = reinterpret_cast<DedispersionTilingData*>(kernelInfo.GetTilingHostAddr());
    ASDSIP_CHECK(tiling != nullptr, "DedispersionTiling get null tiling addr",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    // ---- 形状: 以输入张量为准, 不额外声明, 避免与上层封装不一致 ----
    const Tensor& dataTensor = launchParam.GetInTensor(0);
    ASDSIP_CHECK(dataTensor.desc.dims.size() == static_cast<size_t>(NUM_TWO),
                 "DedispersionTiling: data tensor must be 2-D (nF, nT)",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    const int64_t nF64 = dataTensor.desc.dims[0];
    const int64_t nT64 = dataTensor.desc.dims[1];
    // 入参顺序与 core 的 inTensors{data, freq, dm} 一致: 1=freq, 2=dm
    const int64_t nFreq64 = launchParam.GetInTensor(1).Numel(); // freq
    const int64_t nDm64 = launchParam.GetInTensor(2).Numel();   // dm
    ASDSIP_CHECK(nF64 > 0 && nT64 > 0 && nDm64 > 0, "DedispersionTiling: empty tensor",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_CHECK(nF64 == nFreq64, "DedispersionTiling: freq numel must equal nF",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    // tiling 字段是 uint32, 超界显式拒绝, 防静默截断
    ASDSIP_CHECK(static_cast<uint64_t>(nF64) <= 0xFFFFFFFFull && static_cast<uint64_t>(nT64) <= 0xFFFFFFFFull &&
                     static_cast<uint64_t>(nDm64) <= 0xFFFFFFFFull,
                 "DedispersionTiling: shape exceeds uint32 range", return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    // kernel 内 rel/end/start 均按 int32 运算: nT 超过 2^30 时 rel = t0 + off 可达 2nT-2, 有符号溢出(UB),
    // 表现为静默错算或整段漏加; 这里与 int32 索引安全界对齐, 显式拒绝超界输入。
    constexpr int64_t MAX_NT_FOR_INT32_INDEX = 1LL << 30;
    ASDSIP_CHECK(nT64 <= MAX_NT_FOR_INT32_INDEX, "DedispersionTiling: nT must be <= 2^30 (int32 index range)",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    const uint32_t nF = static_cast<uint32_t>(nF64);
    const uint32_t nT = static_cast<uint32_t>(nT64);
    const uint32_t nDm = static_cast<uint32_t>(nDm64);

    OpParam::Dedispersion param = AnyCast<OpParam::Dedispersion>(launchParam.GetParam());
    const float timeReso = (param.timeReso > 0.0f) ? param.timeReso : 1.0f;
    const float downTimeRate = (param.downTimeRate > 0.0f) ? param.downTimeRate : 1.0f;

    // ---- 平台: 用真实向量核数与 UB 容量 ----
    uint32_t coreNum = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR);
    if (coreNum == 0) {
        coreNum = 1;
    }
    uint64_t ubSize = PlatformInfo::Instance().GetUbSize();
    if (ubSize == 0) {
        ubSize = 192ULL * 1024ULL; // 910B 系列缺省值, 仅兜底
    }

    // 每采样点 UB 占用: acc(f32) + QUEUE_DEPTH×in(f32) + head(8) + out 直取 acc(f32 无额外)
    const uint64_t perElem = 4ULL + static_cast<uint64_t>(QUEUE_DEPTH) * 4ULL + 4ULL;
    uint32_t maxTile = static_cast<uint32_t>((ubSize - UB_RESERVE) / perElem);
    maxTile = maxTile / ALIGN_F * ALIGN_F;
    if (maxTile < MIN_TILE) {
        maxTile = MIN_TILE;
    }

    // ---- 第一步: 时间片先取最大(UB 允许), 并行度不够再对半切 ----
    uint32_t nTile = nT;
    uint32_t nTTiles = 1;
    if (nT > maxTile) {
        nTile = maxTile;
        nTTiles = (nT + nTile - 1) / nTile;
    }
    // 时间片切细会让每个 tile 都要重读 nF 个通道, DMA 描述符数随之翻倍:
    // 910B3 实测 1024×4096×128 从 0.77 ms 退化到 13.5 ms, 因此这里只在"并行度不足"时才对半切,
    // 且下限 MIN_TILE 兜住。
    while (static_cast<uint64_t>(nDm) * nTTiles < static_cast<uint64_t>(coreNum) && nTile > MIN_TILE) {
        uint32_t half = nTile / 2;
        if (half < MIN_TILE) {
            half = MIN_TILE;
        }
        half = half / ALIGN_F * ALIGN_F;
        if (half == 0) {
            break;
        }
        nTile = half;
        nTTiles = (nT + nTile - 1) / nTile;
    }

    // ---- 第二步: DM 分组按"载荷均衡"选, 而不是"tile 数略多于核数" ----
    // 反例(nDm=128/40 核): 每组 3 个 DM -> 43 个 tile -> 40 块里 3 块跑 2 轮, 完工 = 6 个 DM,
    // 效率只有 53%; 按下面的 eff 判据改选每组 1~2 个, 实测 496 -> 696 Gelem/s(1.40×)。
    //   eff = 理想载荷(nDm*nTTiles/coreNum) / 实际载荷(波数 × 每组 DM 数)
    // 枚举上界收紧为 min(nDm, coreNum)(issue #783): actual >= ideal 恒成立且取整数, dp=1 时
    // actual = ceil(ideal) 已达整数下界, 即 eff 在 dp=1 处恒为全局最优, 更大 dp 不会带来严格
    // 更优解; 超大 nDm(1e8+)按 [1, nDm] 全量枚举时 tiling 耗时达秒~分钟级, 收紧后固定为核数
    // 量级, 选组结果不变。dTiles 用 uint64 计算: nDm 接近 uint32 上界时 (nDm + dp - 1) 会
    // 回绕为 0 导致 waves 除零崩溃。
    uint32_t nDmPerBlk = 1;
    double bestEff = -1.0;
    const uint32_t dpUpper = (nDm < coreNum) ? nDm : coreNum;
    for (uint32_t dp = 1; dp <= dpUpper; ++dp) {
        const uint64_t dTiles = (static_cast<uint64_t>(nDm) + dp - 1) / dp;
        const uint64_t tiles64 = dTiles * static_cast<uint64_t>(nTTiles);
        const uint32_t blk = (tiles64 < coreNum) ? static_cast<uint32_t>(tiles64) : coreNum;
        const uint32_t waves = static_cast<uint32_t>((tiles64 + blk - 1) / blk);
        const double actual = static_cast<double>(waves) * static_cast<double>(dp);
        const double ideal = static_cast<double>(nDm) * static_cast<double>(nTTiles) / static_cast<double>(coreNum);
        const double eff = ideal / actual;
        if (eff > bestEff + 1e-9) { // 只有严格更好才换: 平手保留更小的 dp(切得更细, L2 复用更好)
            bestEff = eff;
            nDmPerBlk = dp;
        }
    }
    const uint32_t nDmTiles = (nDm + nDmPerBlk - 1) / nDmPerBlk;
    uint32_t blockDim = nDmTiles * nTTiles;
    if (blockDim > coreNum) {
        blockDim = coreNum; // 多出来的 tile 由 kernel 的 grid-stride 兜
    }
    if (blockDim == 0) {
        blockDim = 1;
    }

    tiling->nF = nF;
    tiling->nT = nT;
    tiling->nDm = nDm;
    tiling->coreNum = blockDim;
    tiling->nTile = nTile;
    tiling->nTTiles = nTTiles;
    tiling->nDmPerBlk = nDmPerBlk;
    tiling->nDmTiles = nDmTiles;
    tiling->timeReso = timeReso;
    tiling->downTimeRate = downTimeRate;

    kernelInfo.SetBlockDim(blockDim);
    // 输出按 (DM 组 × 时间片) 唯一归属, 一个输出元素只由一个 block 写 ⇒ 不需要 workspace/原子加
    kernelInfo.GetScratchSizes().push_back(0);
    ASDSIP_LOG(DEBUG) << "DedispersionTiling: nF=" << nF << " nT=" << nT << " nDm=" << nDm << " nTile=" << nTile
                      << " nTTiles=" << nTTiles << " nDmPerBlk=" << nDmPerBlk << " blockDim=" << blockDim
                      << " eff=" << bestEff;
    ASDSIP_LOG(DEBUG) << "KernelInfo:\n" << kernelInfo.ToString();

    return AsdSip::ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
