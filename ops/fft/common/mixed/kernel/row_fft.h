/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "c_api/asc_simd.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "params/fft_mixed_common.h"
#include "params/fft_c2c_fused_schedule.h"
#include "radix7_first.h"
#include "small_radix_flat.h"
#include "odd_symmetric.h"
#include "odd_radix_dispatch.h"
#include "batched_vf.h"
#include "tile_simd.h"
#include "c2r_vec.h"
#include "r2c_vec.h"
namespace fft_mixed {
template <AscendC::HardEvent Event>
__aicore__ inline void SetRowSlot(int slot)
{
    if (slot == 0)
        AscendC::SetFlag<Event>(EVENT_ID0);
    else
        AscendC::SetFlag<Event>(EVENT_ID1);
}
template <AscendC::HardEvent Event>
__aicore__ inline void WaitRowSlot(int slot)
{
    if (slot == 0)
        AscendC::WaitFlag<Event>(EVENT_ID0);
    else
        AscendC::WaitFlag<Event>(EVENT_ID1);
}
template <bool Paired, int R>
__aicore__ inline void RunVecRadix(__ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* roots, int size, int n,
                                   int radix, int prev, int rows, int stride, bool fast)
{
    if (fast && rows == 1)
        asc_vf_call<OddSymmetricStage<Paired, true, true, R>>(dim3(256), a, b, roots, size, n, radix, prev);
    else if (fast && (prev == 1 || prev * R == size))
        asc_vf_call<BatchedOddStage<Paired, true, true, R>>(dim3(256), a, b, roots, size, n, radix, prev, rows, stride);
    else
        RunOddStageImpl<Paired, R, OddStagePath::VecTile>(a, b, roots, size, n, radix, prev, rows, stride, false);
}
template <bool Paired>
__aicore__ inline void RunFixedC2RStage(__ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* roots, int size, int n,
                                        int radix, int prev, int rows, int stride, bool fast)
{
    switch (radix) {
        case 11:
            RunVecRadix<Paired, 11>(a, b, roots, size, n, radix, prev, rows, stride, fast);
            return;
        case 13:
            RunVecRadix<Paired, 13>(a, b, roots, size, n, radix, prev, rows, stride, fast);
            return;
        case 17:
            RunVecRadix<Paired, 17>(a, b, roots, size, n, radix, prev, rows, stride, fast);
            return;
        case 19:
            RunVecRadix<Paired, 19>(a, b, roots, size, n, radix, prev, rows, stride, fast);
            return;
        case 23:
            RunVecRadix<Paired, 23>(a, b, roots, size, n, radix, prev, rows, stride, fast);
            return;
        case 29:
            RunVecRadix<Paired, 29>(a, b, roots, size, n, radix, prev, rows, stride, fast);
            return;
        case 31:
            RunVecRadix<Paired, 31>(a, b, roots, size, n, radix, prev, rows, stride, fast);
            return;
        case 37:
            RunVecRadix<Paired, 37>(a, b, roots, size, n, radix, prev, rows, stride, fast);
            return;
        case 43:
            RunVecRadix<Paired, 43>(a, b, roots, size, n, radix, prev, rows, stride, fast);
            return;
        default:
            RunOddStageImpl<Paired>(a, b, roots, size, n, radix, prev, rows, stride, false);
    }
}
// Preserve the specialized small-radix formulas; larger prime stages retain
// planar symmetry and single/two-frequency reuse, all over the actual tile rows.
template <OddStagePath Path, bool PlannedC2R = false>
__aicore__ inline __ubuf__ float* ComputeTileButterfly(__ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* roots,
                                                       const __gm__ AsdSip::OpParam::MixedCommonTiling* t, int rows,
                                                       int stride, uint32_t stageModes = 0, int prefixSize = 0)
{
    constexpr bool IncludeRealBoundary = Path == OddStagePath::VecTile;
    using AsdSip::OpParam::C2R_FIXED_RADIX_SHIFT;
    using AsdSip::OpParam::C2R_PREFIX_SPECIALIZED;
    using AsdSip::OpParam::C2RStageMode;
    const int n = t->n, pass = t->pass;
    const bool complex = pass == 0;
    const bool oddReal = !complex && n % 2;
    // The folded prefix has fewer independent columns. The original N still
    // defines the roots used inside each butterfly.
    const bool folded = IncludeRealBoundary && PlannedC2R && (stageModes & AsdSip::OpParam::C2R_FOLDED_VEC);
    const bool evenPairs = IncludeRealBoundary && PlannedC2R && (stageModes & AsdSip::OpParam::C2R_EVEN_PAIRS);
    const bool fastRadix = PlannedC2R && (stageModes & AsdSip::OpParam::C2R_FAST_RADIX);
    // A folded Cube prefix has already performed its first real stage outside this function.
    const bool cubeFold = !IncludeRealBoundary && PlannedC2R && pass == 1 &&
                          (stageModes & AsdSip::OpParam::C2R_FOLDED_VEC);
    const int stages = t->oddStages - int(folded || cubeFold);
    const int q = folded ? t->radix[stages] : 0;
    const int p = folded ? t->prev[stages] : 0;
    const int size = folded ? p * (q / 2 + 1) : prefixSize ? prefixSize : (complex || oddReal ? n : n / 2);
    if (IncludeRealBoundary && (oddReal || pass == 2)) {
        if (folded && pass == 1)
            asc_vf_call<ForwardRealFirst>(dim3(256), a, b, roots, p, q, rows, stride);
        else if (folded)
            asc_vf_call<GatherVecHalf>(dim3(256), a, b, n, q, size, rows, stride);
        else if (evenPairs)
            asc_vf_call<PairedEvenInput>(dim3(256), a, b, roots, n, rows, stride);
        else if (oddReal)
            asc_vf_call<OddRealBoundary<true>>(dim3(256), a, b, n, pass, rows, stride);
        else
            asc_vf_call<BatchedRealBoundary<true>>(dim3(256), a, b, roots, n, rows, stride);
        AscendC::PipeBarrier<PIPE_V>();
        auto* tmp = a;
        a = b;
        b = tmp;
    }
    TilePrefix(a, b, roots, uint32_t(size), uint32_t(n), t->radix2Stages, t->inverse != 0, rows, stride,
               complex || (PlannedC2R && (stageModes & C2R_PREFIX_SPECIALIZED)));
    AscendC::PipeBarrier<PIPE_V>();
    if (((t->radix2Stages + 1) / 2) & 1) {
        auto* tmp = a;
        a = b;
        b = tmp;
    }
    const int packedRows = rows >= 4 ? 4 : rows >= 2 ? 2 : 1;
    const uint32_t fixedStages = stageModes >> C2R_FIXED_RADIX_SHIFT;
    for (int s = 0; s < stages; ++s) {
        const int radix = t->radix[s], prev = t->prev[s];
        const auto mode = static_cast<C2RStageMode>(stageModes & 3U);
        if constexpr (PlannedC2R)
            stageModes >>= 2;
        const bool first = complex && prev == 1;
        const bool narrowGroup = prev > 1 && prev <= 32 / packedRows;
        if (radix == 3) {
            if (PlannedC2R ? mode == C2RStageMode::First : first || (prev == 1 && pass == 2 && oddReal && t->tail == 0))
                TileRadix3First(a, b, size, t->inverse != 0, rows, stride);
            else if (PlannedC2R ? mode == C2RStageMode::Packed : complex && narrowGroup)
                TileRadix3Packed(a, b, roots, size, n, prev, t->inverse != 0, rows, stride);
            else
                TileRadix3(a, b, roots, size, n, prev, t->inverse != 0, rows, stride);
        } else if (radix == 5) {
            const bool wideV5 = complex || (pass == 2 && oddReal && t->tail == 0);
            if (PlannedC2R ? mode == C2RStageMode::First : wideV5 && prev == 1)
                TileRadix5First(a, b, size, t->inverse != 0, rows, stride);
            else if (PlannedC2R ? mode == C2RStageMode::Packed : wideV5 && narrowGroup)
                TileRadix5Packed(a, b, roots, size, n, prev, t->inverse != 0, rows, stride);
            else
                TileRadix5(a, b, roots, size, n, prev, t->inverse != 0, rows, stride);
        } else if (radix == 7) {
            const int cols = 64 / packedRows;
            const int butterflies = size / 7;
            if (PlannedC2R ? mode == C2RStageMode::First : first)
                TileRadix7First(a, b, size, t->inverse != 0, rows, stride);
            else if (PlannedC2R ? mode == C2RStageMode::Packed :
                                  (complex || (pass == 2 && oddReal && t->tail == 0)) && prev > 1 && prev < cols &&
                                      (butterflies + cols - 1) / cols < butterflies / prev)
                TileRadix7<true>(a, b, roots, size, n, prev, t->inverse != 0, rows, stride);
            else
                TileRadix7<false>(a, b, roots, size, n, prev, t->inverse != 0, rows, stride);
        } else if (pass == 2 && radix >= 47 && radix <= 127) {
            // Tiling has already removed the Cube tail and factored the remaining axis into primes.
            if (PlannedC2R ? mode == C2RStageMode::TwoFrequencies : t->twoFrequencies != 0)
                RunMidPrimeC2R<true>(a, b, roots, size, n, radix, prev, rows, stride);
            else
                RunMidPrimeC2R<false>(a, b, roots, size, n, radix, prev, rows, stride);
        } else if (PlannedC2R && (fixedStages & (1U << s))) {
            if (mode == C2RStageMode::TwoFrequencies)
                RunFixedC2RStage<true>(a, b, roots, size, n, radix, prev, rows, stride, fastRadix);
            else
                RunFixedC2RStage<false>(a, b, roots, size, n, radix, prev, rows, stride, fastRadix);
        } else if (PlannedC2R && radix == 41) {
            if (mode == C2RStageMode::TwoFrequencies)
                RunVecRadix<true, 41>(a, b, roots, size, n, radix, prev, rows, stride, fastRadix);
            else
                RunVecRadix<false, 41>(a, b, roots, size, n, radix, prev, rows, stride, fastRadix);
        } else if (PlannedC2R ? mode == C2RStageMode::TwoFrequencies : t->twoFrequencies != 0) {
            RunOddStage<true, Path>(a, b, roots, size, n, radix, prev, rows, stride, complex);
        } else {
            RunOddStage<false, Path>(a, b, roots, size, n, radix, prev, rows, stride, complex);
        }
        AscendC::PipeBarrier<PIPE_V>();
        if (radix <= 7) {
            auto* tmp = a;
            a = b;
            b = tmp;
        }
    }
    if (folded && pass == 1) {
        asc_vf_call<UnfoldRealOutput>(dim3(256), a, b, n, q, rows, stride);
        AscendC::PipeBarrier<PIPE_V>();
        return b;
    }
    if (folded) {
        asc_vf_call<TwistVecHalf>(dim3(256), a, b, roots, p, size, rows, stride);
        AscendC::PipeBarrier<PIPE_V>();
        if (q == 3)
            SmallRealVecTail<3>(b, a, p, rows, stride);
        else if (q == 5)
            SmallRealVecTail<5>(b, a, p, rows, stride);
        else if (q == 7)
            SmallRealVecTail<7>(b, a, p, rows, stride);
        else
            asc_vf_call<RealVecTail>(dim3(256), b, a, roots, p, q, rows, stride);
        AscendC::PipeBarrier<PIPE_V>();
        return a;
    }
    if (IncludeRealBoundary && oddReal) {
        asc_vf_call<OddRealBoundary<false>>(dim3(256), a, b, n, pass, rows, stride);
        AscendC::PipeBarrier<PIPE_V>();
        return pass == 1 ? a : b;
    }
    if (IncludeRealBoundary && pass == 1) {
        if (evenPairs)
            asc_vf_call<PairedEvenOutput>(dim3(256), a, b, roots, n, rows, stride);
        else
            asc_vf_call<BatchedRealBoundary<false>>(dim3(256), a, b, roots, n, rows, stride);
        AscendC::PipeBarrier<PIPE_V>();
        a = b;
    }
    return a;
}
__aicore__ inline void GetTileRowRange(const __gm__ AsdSip::OpParam::MixedCommonTiling* t, int& start, int& count)
{
    const int blocks = AscendC::GetBlockNum(), block = AscendC::GetBlockIdx();
    const int group = t->rowGroup, groups = (t->rows - 1) / group + 1;
    const int q = groups / blocks, rem = groups % blocks;
    start = (block * q + (block < rem ? block : rem)) * group;
    const int assigned = (q + (block < rem)) * group;
    count = assigned < t->rows - start ? assigned : t->rows - start;
}
// For equally sized contiguous row assignments only the end of one block
// can share a 32-byte line with the beginning of the next. Separate those
// transfers with one common barrier, after the first DMA has completed.
template <bool PlannedC2R>
__aicore__ inline void StoreVecTile(__gm__ float* output, __ubuf__ float* result, int rows, int floats, int pitch,
                                    int stride, int tile, int tiles, bool phased)
{
    const bool late = PlannedC2R && phased && tiles == 1 && (AscendC::GetBlockIdx() & 1);
    if (!late)
        asc_copy_ub2gm_align(output, result, rows, floats * 4, 0, pitch * 4, stride * 4);
    if (PlannedC2R && phased && tile == 0) {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
    }
    if (late)
        asc_copy_ub2gm_align(output, result, rows, floats * 4, 0, pitch * 4, stride * 4);
}

template <bool CompactReal, int Slots, bool PlannedC2R, class Schedule, class Block>
__aicore__ inline void RowsTileAdaptive(__gm__ float* input, __gm__ float* coeff, __gm__ float* output,
                                        const __gm__ AsdSip::OpParam::MixedCommonTiling* t,
                                        const __gm__ Schedule* schedule, const __gm__ Block* block, uint32_t fullModes,
                                        uint32_t lastModes, __ubuf__ float* arena)
{
    static_assert(Slots == 1 || Slots == 2);
    static_assert(Slots == 2 || !CompactReal);
    // Key 26 fits one row in two data regions, with no prefetch slot.
    // The 212 KiB arena reserves exactly
    // 2*N root floats; each of the data regions is 32-byte aligned.
    constexpr int ArenaFloats = 212 * 1024 / sizeof(float);
    const int n = t->n, pass = t->pass;
    // Real FFT uses N/2 complex values. N+128 also covers the N+2 half spectrum.
    const int stride = schedule ? schedule->stride : ((CompactReal ? n : 2 * n) + 135) / 8 * 8;
    const int SlotFloats = schedule ? schedule->capacity : ((ArenaFloats - 2 * n) / (2 * Slots) / 8) * 8;
    __ubuf__ float* a = arena;
    __ubuf__ float* b = arena + Slots * SlotFloats;
    __ubuf__ float* roots = arena + 2 * Slots * SlotFloats;
    const int tileRows = schedule ? schedule->tileRows : SlotFloats / stride;
    int start, count;
    if (block) {
        start = block->start;
        count = block->count;
    } else {
        GetTileRowRange(t, start, count);
    }
    const int inFloats = pass == 1 ? n : pass == 2 ? 2 * (n / 2 + 1) : 2 * n;
    const int outFloats = pass == 1 ? 2 * (n / 2 + 1) : pass == 2 ? n : 2 * n;
    const int inStride = pass == 0 ? t->complexRowStride : inFloats;
    const int outStride = t->complexRowStride ? t->complexRowStride : outFloats;
    const int tiles = block ? block->tiles : (count + tileRows - 1) / tileRows;
    asc_copy_gm2ub_align(roots, coeff, 1, n * 8, 0, 0, false, 0, 0, 0);
    const int firstRows = count < tileRows ? count : tileRows;
    asc_copy_gm2ub_align(a, input + int64_t(start) * inStride, firstRows, inFloats * 4, 0, 0, false, 0, inStride * 4,
                         stride * 4);
    SetRowSlot<AscendC::HardEvent::MTE2_V>(0);
    for (int tile = 0; tile < tiles; ++tile) {
        const int slot = tile % Slots, next = (tile + 1) % Slots;
        if constexpr (Slots == 2) {
            if (tile + 1 < tiles) {
                if (tile > 0)
                    WaitRowSlot<AscendC::HardEvent::MTE3_MTE2>(next);
                const int left = count - (tile + 1) * tileRows;
                const int rows = left < tileRows ? left : tileRows;
                asc_copy_gm2ub_align(a + next * SlotFloats, input + int64_t(start + (tile + 1) * tileRows) * inStride,
                                     rows, inFloats * 4, 0, 0, false, 0, inStride * 4, stride * 4);
                SetRowSlot<AscendC::HardEvent::MTE2_V>(next);
            }
        }
        WaitRowSlot<AscendC::HardEvent::MTE2_V>(slot);
        const int left = count - tile * tileRows, rows = left < tileRows ? left : tileRows;
        __ubuf__ float* result = ComputeTileButterfly<OddStagePath::VecTile, PlannedC2R>(
            a + slot * SlotFloats, b + slot * SlotFloats, roots, t, rows, stride,
            tile + 1 == tiles ? lastModes : fullModes);
        SetRowSlot<AscendC::HardEvent::V_MTE3>(slot);
        WaitRowSlot<AscendC::HardEvent::V_MTE3>(slot);
        StoreVecTile<PlannedC2R>(output + int64_t(start + tile * tileRows) * outStride, result, rows, outFloats,
                                 outStride, stride, tile, tiles,
                                 t->complexRowStride == outFloats && outFloats % 8 != 0 &&
                                     (t->pass == 2 || (t->pass == 1 && t->rowGroup == 1)));
        SetRowSlot<AscendC::HardEvent::MTE3_MTE2>(slot);
        if constexpr (Slots == 1) {
            WaitRowSlot<AscendC::HardEvent::MTE3_MTE2>(slot);
            if (tile + 1 < tiles) {
                const int remain = count - (tile + 1) * tileRows;
                const int nextRows = remain < tileRows ? remain : tileRows;
                asc_copy_gm2ub_align(a, input + int64_t(start + (tile + 1) * tileRows) * inStride, nextRows,
                                     inFloats * 4, 0, 0, false, 0, inStride * 4, stride * 4);
                SetRowSlot<AscendC::HardEvent::MTE2_V>(0);
            }
        }
    }
    if constexpr (Slots == 2) {
        WaitRowSlot<AscendC::HardEvent::MTE3_MTE2>(0);
        if (tiles > 1)
            WaitRowSlot<AscendC::HardEvent::MTE3_MTE2>(1);
    }
}
// Three complete tile buffers rotate through input, compute scratch and output.
// The previous output must finish MTE3 before that buffer is reused by MTE2.
template <bool CompactReal, bool PlannedC2R, class Schedule, class Block>
__aicore__ inline void RowsTileThree(__gm__ float* input, __gm__ float* coeff, __gm__ float* output,
                                     const __gm__ AsdSip::OpParam::MixedCommonTiling* t,
                                     const __gm__ Schedule* schedule, const __gm__ Block* block, uint32_t fullModes,
                                     uint32_t lastModes, __ubuf__ float* arena)
{
    constexpr int ArenaFloats = 212 * 1024 / sizeof(float);
    const int n = t->n, stride = schedule ? schedule->stride : ((CompactReal ? n : 2 * n) + 135) / 8 * 8;
    const int inFloats = t->pass == 0 ? 2 * n : t->pass == 1 ? n : 2 * (n / 2 + 1);
    const int outFloats = t->pass == 0 ? 2 * n : t->pass == 1 ? 2 * (n / 2 + 1) : n;
    const int inStride = t->pass == 0 ? t->complexRowStride : inFloats;
    const int outStride = t->complexRowStride ? t->complexRowStride : outFloats;
    const int capacity = schedule ? schedule->capacity : ((ArenaFloats - 2 * n) / 3 / 8) * 8;
    const int tileRows = schedule ? schedule->tileRows : capacity / stride;
    __ubuf__ float* current = arena;
    __ubuf__ float* scratch = arena + capacity;
    __ubuf__ float* spare = arena + 2 * capacity;
    __ubuf__ float* roots = arena + 3 * capacity;
    int start, count;
    if (block) {
        start = block->start;
        count = block->count;
    } else {
        GetTileRowRange(t, start, count);
    }
    const int tiles = block ? block->tiles : (count + tileRows - 1) / tileRows;
    asc_copy_gm2ub_align(roots, coeff, 1, n * 8, 0, 0, false, 0, 0, 0);
    const int firstRows = count < tileRows ? count : tileRows;
    asc_copy_gm2ub_align(current, input + int64_t(start) * inStride, firstRows, inFloats * 4, 0, 0, false, 0,
                         inStride * 4, stride * 4);
    SetRowSlot<AscendC::HardEvent::MTE2_V>(0);
    for (int tile = 0; tile < tiles; ++tile) {
        // Consume every output-completion flag, including the penultimate one
        // when the last tile has no further input to prefetch.
        if (tile > 0)
            WaitRowSlot<AscendC::HardEvent::MTE3_MTE2>(0);
        if (tile + 1 < tiles) {
            const int left = count - (tile + 1) * tileRows;
            const int rows = left < tileRows ? left : tileRows;
            asc_copy_gm2ub_align(spare, input + int64_t(start + (tile + 1) * tileRows) * inStride, rows, inFloats * 4,
                                 0, 0, false, 0, inStride * 4, stride * 4);
            SetRowSlot<AscendC::HardEvent::MTE2_V>((tile + 1) % 2);
        }
        WaitRowSlot<AscendC::HardEvent::MTE2_V>(tile % 2);
        const int left = count - tile * tileRows, rows = left < tileRows ? left : tileRows;
        __ubuf__ float* result = ComputeTileButterfly<OddStagePath::VecTile, PlannedC2R>(
            current, scratch, roots, t, rows, stride, tile + 1 == tiles ? lastModes : fullModes);
        SetRowSlot<AscendC::HardEvent::V_MTE3>(0);
        WaitRowSlot<AscendC::HardEvent::V_MTE3>(0);
        StoreVecTile<PlannedC2R>(output + int64_t(start + tile * tileRows) * outStride, result, rows, outFloats,
                                 outStride, stride, tile, tiles,
                                 t->complexRowStride == outFloats && outFloats % 8 != 0 &&
                                     (t->pass == 2 || (t->pass == 1 && t->rowGroup == 1)));
        SetRowSlot<AscendC::HardEvent::MTE3_MTE2>(0);
        // Keep the output buffer unavailable to the next compute; the other
        // compute buffer becomes scratch. The already-prefetched spare is input.
        __ubuf__ float* freeBuffer = result == current ? scratch : current;
        current = spare;
        scratch = freeBuffer;
        spare = result;
    }
    WaitRowSlot<AscendC::HardEvent::MTE3_MTE2>(0);
}
// A row owns exactly N complex values. Adjacent rows may touch the same
// 32-byte block. Rows of the same parity cannot share one for N >= 4.
// Every launched AIV reaches the barrier once, even a dummy Cube partner.
__aicore__ inline void StoreOrderedRow(__gm__ float* out, __ubuf__ float* data, int row, int n, int batch)
{
    if ((row & 1) == 0 && row < batch)
        asc_copy_ub2gm_align(out + int64_t(row) * 2 * n, data, 1, n * 8, 0, 0, 0);
    AscendC::SyncAll<true>();
    if ((row & 1) && row < batch)
        asc_copy_ub2gm_align(out + int64_t(row) * 2 * n, data, 1, n * 8, 0, 0, 0);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void OrderedRow(__gm__ float* in, __gm__ float* coeff, __gm__ float* out,
                                  const __gm__ AsdSip::OpParam::MixedCommonTiling* t,
                                  const __gm__ AsdSip::OpParam::C2CFusedSchedule* schedule)
{
    __ubuf__ float arena[212 * 1024 / sizeof(float)];
    const int row = AscendC::GetBlockIdx(), n = t->n, stride = schedule->stride;
    auto* scratch = arena + stride;
    auto* roots = scratch + stride;
    asc_copy_gm2ub_align(roots, coeff, 1, n * 8, 0, 0, false, 0, 0, 0);
    asc_copy_gm2ub_align(arena, in + int64_t(row) * 2 * n, 1, n * 8, 0, 0, false, 0, 0, 0);
    AscendC::PipeBarrier<PIPE_ALL>();
    auto* result = ComputeTileButterfly<OddStagePath::WholeRow>(arena, scratch, roots, t, 1, stride);
    AscendC::PipeBarrier<PIPE_ALL>();
    StoreOrderedRow(out, result, row, n, t->rows);
}
} // namespace fft_mixed
