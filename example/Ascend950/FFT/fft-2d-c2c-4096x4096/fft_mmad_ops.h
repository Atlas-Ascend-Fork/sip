/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_MMAD_OPS_H
#define FFT_MMAD_OPS_H

// ═══════════════════════════════════════════════════════════════════════════
// fft_mmad_ops.h — 手写 MMAD GEMM（AIC 侧）可复用 device 三件套
//
// 【定位】这是「让 FFT 用上 fft_mmad」的产品头，也是本示例自测壳复用的唯一核心。
//   后续由 FFT 主链路接入，在 AIC 分支里调用：
//     MmadInitFlags();                          // 核内事件初始化（一次）
//     MmadInitW(resource, gmCoeffs, off, 0);    // W 常驻 L0A（一次）
//     RunMmadToUb(resource, gmB, bOff, 0, ubGemm);  // 每轮 GEMM → ubGemm
//   本示例的 fft_mmad_main.cpp 用完全相同的调用方式做精度自测。
//
// 【形状】单次 MMAD 的 GEMM 规格：M = K = 32、N = 512（FP32）；
//   W 32×32×4B = 4KB 常驻 L0A 全程复用；B 片 K×N/2 = 32×256×4B = 32KB。
//   Fixpipe SPLIT_N：L0C 全量 32×512 → 两个 AIV 各得紧凑半列（32×256）。
//
// 【同步】核内事件 flag 必须初始化 Set 一次（表示“缓冲可用”），否则首轮 WaitFlag
//   永不通过 → 死锁。因此 kernel bootstrap 必须先调 MmadInitFlags()。
//   事件按 (HardEvent, EventID) 对独立，与接入方 kernel 的事件互不干扰。
//
// 【缓冲布局（L1A/L1B 共用 l1Buf，勿重叠）】
//   L1A W: [0, 4KB)         L1B0: [8KB, 40KB)      L1B1: [40KB, 72KB)
//   L0A（独立）: W [0, 4KB)  L0B（独立）: 片0 [0,32KB) / 片1 [32KB,64KB)
//   L0C（独立）: 全量 32×512 = 64KB
//
// 【wSlot】0 = 单份 W（当前仅用 0）；保留参数以便将来扩展为多 W 槽。
// ═══════════════════════════════════════════════════════════════════════════

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

using namespace AscendC;
using namespace Catlass;

namespace FftMmad {

using MmadElement = float;
using MmadLayoutTag = layout::RowMajor;
using MmadArchTag = Arch::Ascend950;

constexpr uint32_t MM_M = 32;       // GEMM 行数 M
constexpr uint32_t MM_K = 32;       // GEMM 归约维 K
constexpr uint32_t MM_N = 512;      // GEMM 列数 N
constexpr uint32_t MM_HALF_N = 256; // SPLIT_N：每 AIV 列数

constexpr uint32_t MM_L1A_BYTES = MM_M * MM_K * sizeof(float);            // W: 4KB
constexpr uint32_t MM_L1B_SLICE_BYTES = MM_K * MM_HALF_N * sizeof(float); // B 片: 32KB
constexpr uint32_t MM_L0A_BYTES = MM_M * MM_K * sizeof(float);            // W: 4KB
constexpr uint32_t MM_L0B_SLICE_BYTES = MM_K * MM_HALF_N * sizeof(float); // B 片: 32KB
constexpr uint32_t MM_L0C_BYTES = MM_M * MM_N * sizeof(float);            // C: 64KB

// L1A/L1B 共用 l1Buf 的段布局（勿重叠）
constexpr uint32_t MM_L1A_STRIDE = MM_L1A_BYTES;   // 每 W 的 L1A 槽（4KB）
constexpr uint32_t MM_L1B_BASE = 2 * MM_L1A_BYTES; // L1B 区起点（8KB）
constexpr uint32_t MM_L0A_STRIDE = MM_L0A_BYTES;   // 每 W 的 L0A 槽（4KB）

// 核内事件 ID（本文件专用；与接入方 kernel 的事件按 (HardEvent,ID) 对独立）
constexpr int32_t MM_EV_L1A = 0;  // L1A (W)，MTE1_MTE2 类型
constexpr int32_t MM_EV_L1B0 = 1; // L1B 片 0，MTE1_MTE2 类型
constexpr int32_t MM_EV_L1B1 = 2; // L1B 片 1，MTE1_MTE2 类型
constexpr int32_t MM_EV_L0A = 0;  // L0A (W)，M_MTE1 类型
constexpr int32_t MM_EV_L0B0 = 1; // L0B 片 0，M_MTE1 类型
constexpr int32_t MM_EV_L0B1 = 2; // L0B 片 1，M_MTE1 类型
constexpr int32_t MM_EV_L0C = 0;  // L0C，FIX_M 类型

// ══ 核内事件初始化（进入主循环前调用一次）══
CATLASS_DEVICE void MmadInitFlags()
{
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(MM_EV_L1A);  // L1A 可写（W）
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(MM_EV_L1B0); // L1B0 可写
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(MM_EV_L1B1); // L1B1 可写
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(MM_EV_L0A);     // L0A 可写（W）
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(MM_EV_L0B0);    // L0B0 可写
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(MM_EV_L0B1);    // L0B1 可写
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(MM_EV_L0C);      // L0C 可写
}

// ══ W 常驻初始化（bootstrap 一次）：W（GM）→ L1A → L0A 常驻，之后复用零搬运 ══
CATLASS_DEVICE void MmadInitW(Arch::Resource<MmadArchTag>& resource, __gm__ float* gmW, int64_t wOffset, uint32_t wSlot)
{
    auto l1ABuf = resource.l1Buf.template GetBufferByByte<MmadElement>(wSlot * MM_L1A_STRIDE);
    auto l0ABuf = resource.l0ABuf.template GetBufferByByte<MmadElement>(wSlot * MM_L0A_STRIDE);
    GlobalTensor<MmadElement> gmA_t;
    gmA_t.SetGlobalBuffer((__gm__ MmadElement*)(gmW + wOffset));

    auto layoutA = tla::MakeLayout<MmadElement, MmadLayoutTag>(MM_M, MM_K);
    auto tensorA = tla::MakeTensor(gmA_t, layoutA, Arch::PositionGM{});

    using FftTileCopy = Gemm::Tile::PackedTileCopyTlaToUB<MmadArchTag, MmadElement, MmadLayoutTag, MmadElement,
                                                          MmadLayoutTag, MmadElement, MmadLayoutTag, void,
                                                          Gemm::Tile::CopyL0CToUBMode::SPLIT_N>;

    auto l1ALayout = tla::MakeLayout<MmadElement, FftTileCopy::LayoutTagL1A>(MM_M, MM_K);
    auto l0ALayout = tla::MakeLayout<MmadElement, FftTileCopy::LayoutTagL0A>(MM_M, MM_K);
    auto tensorL1A = tla::MakeTensor(l1ABuf, l1ALayout, Arch::PositionL1{});
    auto tensorL0A = tla::MakeTensor(l0ABuf, l0ALayout, Arch::PositionL0A{});

    using CopyGmToL1A = typename FftTileCopy::template CopyGmToL1A<decltype(tensorA)>;
    using CopyL1ToL0A = typename FftTileCopy::CopyL1ToL0A;
    CopyGmToL1A copyGmToL1A;
    CopyL1ToL0A copyL1ToL0A;

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(MM_EV_L1A); // 消费 MmadInitFlags 的初始 Set
    auto tileW = GetTile(tensorA, tla::MakeCoord(0u, 0u), tla::MakeShape(MM_M, MM_K));
    copyGmToL1A(tensorL1A, tileW);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(MM_EV_L1A);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(MM_EV_L1A);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(MM_EV_L0A); // 消费 MmadInitFlags 的初始 Set
    auto tileL1A = GetTile(tensorL1A, tla::MakeCoord(0u, 0u), tla::MakeShape(MM_M, MM_K));
    copyL1ToL0A(tensorL0A, tileL1A);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(MM_EV_L1A); // 释放 L1A
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(MM_EV_L0A);    // 释放 L0A
}

// ══ 单轮 GEMM：W@B → C@ubGemm（SPLIT_N 半列给双 AIV）══
// B 从 GM 读（L1B0/L0B0 片 0 + L1B1/L0B1 片 1 双缓冲重叠），
// 两次 Mmad 写 L0C 左右半，Fixpipe SPLIT_N → ubGemm。
CATLASS_DEVICE void RunMmadToUb(Arch::Resource<MmadArchTag>& resource, __gm__ float* gmB, int64_t bOffset,
                                uint32_t wSlot, LocalTensor<MmadElement>& ubGemm)
{
    // L1A（只读 W 常驻）、L1B0/L1B1（B 双缓冲）
    auto l1ABuf = resource.l1Buf.template GetBufferByByte<MmadElement>(wSlot * MM_L1A_STRIDE);
    auto l1B0Buf = resource.l1Buf.template GetBufferByByte<MmadElement>(MM_L1B_BASE);
    auto l1B1Buf = resource.l1Buf.template GetBufferByByte<MmadElement>(MM_L1B_BASE + MM_L1B_SLICE_BYTES);
    auto l0ABuf = resource.l0ABuf.template GetBufferByByte<MmadElement>(wSlot * MM_L0A_STRIDE);
    auto l0B0Buf = resource.l0BBuf.template GetBufferByByte<MmadElement>(0);
    auto l0B1Buf = resource.l0BBuf.template GetBufferByByte<MmadElement>(MM_L0B_SLICE_BYTES);
    auto l0CBuf = resource.l0CBuf.template GetBufferByByte<MmadElement>(0);

    GlobalTensor<MmadElement> gmB_t;
    gmB_t.SetGlobalBuffer((__gm__ MmadElement*)(gmB + bOffset));

    auto layoutB = tla::MakeLayout<MmadElement, MmadLayoutTag>(MM_K, MM_N);
    auto layoutC = tla::MakeLayout<MmadElement, MmadLayoutTag>(MM_M, MM_N);
    auto tensorB = tla::MakeTensor(gmB_t, layoutB, Arch::PositionGM{});
    auto tensorC = tla::MakeTensor(ubGemm, layoutC, Arch::PositionUB{});

    using FftTileCopy = Gemm::Tile::PackedTileCopyTlaToUB<MmadArchTag, MmadElement, MmadLayoutTag, MmadElement,
                                                          MmadLayoutTag, MmadElement, MmadLayoutTag, void,
                                                          Gemm::Tile::CopyL0CToUBMode::SPLIT_N>;

    auto l1ALayout = tla::MakeLayout<MmadElement, FftTileCopy::LayoutTagL1A>(MM_M, MM_K);
    auto l0ALayout = tla::MakeLayout<MmadElement, FftTileCopy::LayoutTagL0A>(MM_M, MM_K);
    auto l0CLayout = tla::MakeLayoutL0C(MM_M, MM_N);
    auto l1BSliceLayout = tla::MakeLayout<MmadElement, FftTileCopy::LayoutTagL1B>(MM_K, MM_HALF_N);
    auto l0BSliceLayout = tla::MakeLayout<MmadElement, FftTileCopy::LayoutTagL0B>(MM_K, MM_HALF_N);

    auto tensorL1A = tla::MakeTensor(l1ABuf, l1ALayout, Arch::PositionL1{});
    auto tensorL0A = tla::MakeTensor(l0ABuf, l0ALayout, Arch::PositionL0A{});
    auto tensorL1B0 = tla::MakeTensor(l1B0Buf, l1BSliceLayout, Arch::PositionL1{});
    auto tensorL1B1 = tla::MakeTensor(l1B1Buf, l1BSliceLayout, Arch::PositionL1{});
    auto tensorL0B0 = tla::MakeTensor(l0B0Buf, l0BSliceLayout, Arch::PositionL0B{});
    auto tensorL0B1 = tla::MakeTensor(l0B1Buf, l0BSliceLayout, Arch::PositionL0B{});
    auto tensorL0C = tla::MakeTensor(l0CBuf, l0CLayout, Arch::PositionL0C{});

    using CopyGmToL1B = typename FftTileCopy::template CopyGmToL1B<decltype(tensorB)>;
    using CopyL1ToL0B = typename FftTileCopy::CopyL1ToL0B;
    using CopyL0CToDst = typename FftTileCopy::template CopyL0CToDst<decltype(tensorC)>;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToDst copyL0CToDst;

    // ── 片 0：B[:,0:256] → L1B0 → L0B0 → MMAD → L0C[左半] ──
    auto tileB0 = GetTile(tensorB, tla::MakeCoord(0u, 0u), tla::MakeShape(MM_K, MM_HALF_N));
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(MM_EV_L1B0); // 首轮消费 MmadInitFlags 初始 Set
    copyGmToL1B(tensorL1B0, tileB0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(MM_EV_L1B0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(MM_EV_L1B0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(MM_EV_L0B0); // 首轮消费 MmadInitFlags 初始 Set
    auto tileL1B0 = GetTile(tensorL1B0, tla::MakeCoord(0u, 0u), tla::MakeShape(MM_K, MM_HALF_N));
    copyL1ToL0B(tensorL0B0, tileL1B0);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(MM_EV_L1B0); // 释放 L1B0
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(MM_EV_L0B0);    // 释放 L0B0

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(MM_EV_L0B0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(MM_EV_L0C); // 首轮消费 MmadInitFlags 初始 Set
    auto l0CLeft = tensorL0C.data();
    {
        AscendC::MmadParams mmadParams;
        mmadParams.m = MM_M;
        mmadParams.n = MM_HALF_N;
        mmadParams.k = MM_K;
        mmadParams.unitFlag = 0;
        mmadParams.cmatrixInitVal = true;
        mmadParams.disableGemv = true;
        AscendC::Mmad(l0CLeft, tensorL0A.data(), tensorL0B0.data(), mmadParams);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(MM_EV_L0B0);

    // ── 片 1 预取：B[:,256:512] → L1B1（与片 0 cube 重叠）──
    auto tileB1 = GetTile(tensorB, tla::MakeCoord(0u, MM_HALF_N), tla::MakeShape(MM_K, MM_HALF_N));
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(MM_EV_L1B1); // 首轮消费 MmadInitFlags 初始 Set
    copyGmToL1B(tensorL1B1, tileB1);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(MM_EV_L1B1);

    // ── 片 1：L1B1 → L0B1 → MMAD → L0C[右半] ──
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(MM_EV_L1B1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(MM_EV_L0B1); // 首轮消费 MmadInitFlags 初始 Set
    auto tileL1B1 = GetTile(tensorL1B1, tla::MakeCoord(0u, 0u), tla::MakeShape(MM_K, MM_HALF_N));
    copyL1ToL0B(tensorL0B1, tileL1B1);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(MM_EV_L1B1); // 释放 L1B1
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(MM_EV_L0B1);    // 释放 L0B1

    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(MM_EV_L0B1);
    auto l0CRight = resource.l0CBuf.template GetBufferByByte<MmadElement>(MM_L0C_BYTES / 2);
    {
        AscendC::MmadParams mmadParams;
        mmadParams.m = MM_M;
        mmadParams.n = MM_HALF_N;
        mmadParams.k = MM_K;
        mmadParams.unitFlag = 0;
        mmadParams.cmatrixInitVal = true;
        mmadParams.disableGemv = true;
        AscendC::Mmad(l0CRight, tensorL0A.data(), tensorL0B1.data(), mmadParams);
    }
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(MM_EV_L0B1);

    // ── Fixpipe SPLIT_N：L0C 全量 → ubGemm（两 AIV 各半列）──
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(MM_EV_L0C);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(MM_EV_L0C);
    auto tensorBlockC = GetTile(tensorC, tla::MakeCoord(0u, 0u), tla::MakeShape(MM_M, MM_N));
    copyL0CToDst(tensorBlockC, tensorL0C);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(MM_EV_L0C);
}

} // namespace FftMmad

#endif // FFT_MMAD_OPS_H
