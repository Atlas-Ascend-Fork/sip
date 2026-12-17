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
#include "cube_tail_tiles.h"

namespace fft_cube_tiles {
__aicore__ inline void WriteC2RTile(__gm__ float* output, __ubuf__ float* data, const __gm__ Tiling* t, int row,
                                    int tileRows, int rowFloats)
{
    const int outFloats = t->n;
    // Only adjacent output tiles can share a 32-byte block. All AIVs join
    // the barrier, including the dummy partner of an odd batch.
    const bool phased = t->pass == 2 && t->complexRowStride == t->n && t->n % 8 != 0;
    const int storePhase = (tileRows == 2 ? row / 2 : row) & 1;
    const int validRows = t->rows - row < tileRows ? t->rows - row : tileRows;
    const int outStride = t->complexRowStride ? t->complexRowStride : outFloats;
    for (int phase = 0; phase < (phased ? 2 : 1); ++phase) {
        if (validRows > 0 && (!phased || phase == storePhase))
            asc_copy_ub2gm_align(output + int64_t(outStride) * row, data, validRows, outFloats * 4, 0, outStride * 4,
                                 rowFloats * 4);
        if (phased && phase == 0)
            SyncAll<true>();
    }
    PipeBarrier<PIPE_ALL>();
}
template <int J, int T>
__aicore__ inline void FinishC2RTile(__gm__ float* output, __ubuf__ float* returns, __ubuf__ float* x,
                                     const __gm__ Tiling* t, int slot, int row, int prefix, int tileRows, int rowFloats,
                                     bool realOutput)
{
    constexpr int fragment = 2 * J * T;
    auto* even = returns + 2 * slot * fragment;
    auto* origin = returns + 4 * fragment + 2 * slot * J;
    const int q = t->tail;
    CrossCoreWaitFlag<2, PIPE_V>(8 + slot);
    RestoreOutput<J, T, true>(realOutput, even, even + fragment, origin, x, 0, 0, prefix, q, tileRows, rowFloats);
    PipeBarrier<PIPE_ALL>();
    WriteC2RTile(output, x, t, row, tileRows, rowFloats);
}
// Each split task owns J consecutive prefix positions at every frequency.
// The last (dummy) partner participates in synchronization but owns no GM.
template <int J>
__aicore__ inline void WriteSplitTile(__gm__ float* output, __ubuf__ float* data, int task, int tasks, int q,
                                      int directPrefix, bool realOnly)
{
    if (task >= tasks)
        return;
    if (directPrefix) {
        const int groups = (directPrefix + J - 1) / J;
        const int row = task / groups, first = (task % groups) * J;
        const int valid = directPrefix - first < J ? directPrefix - first : J;
        const int64_t start = (int64_t(row) * q * directPrefix + first) * 2;
        asc_copy_ub2gm_align(output + start, data, q, valid * 8, 0, directPrefix * 8, J * 8);
    } else {
        const int count = J * q * (realOnly ? 1 : 2);
        asc_copy_ub2gm_align(output + int64_t(task) * count, data, 1, count * sizeof(float), 0, 0, 0);
    }
    PipeBarrier<PIPE_ALL>();
}

template <int J, int T, bool PreTwisted>
__aicore__ inline void CubeC2R(__gm__ float* weights, const __gm__ Tiling* t)
{
    Cube<J, T, false, false, PreTwisted, false, false, true, !PreTwisted>(weights, t);
}

template <int J, int T, bool PreTwisted>
__aicore__ inline void VectorC2R(__gm__ float* xg, __gm__ float* rg, __gm__ float* yg, const __gm__ Tiling* t,
                                 int directPrefix = 0, bool splitRealOnly = false)
{
    constexpr int fragment = 2 * J * T;
    const int N = t->n, Q = t->tail;
    const bool packedReal = !PreTwisted && N % 2 == 0;
    const bool realOutput = PreTwisted ? splitRealOnly : !packedReal;
    const int prefix = (packedReal ? N / 2 : N) / Q;
    const int tileRows = PreTwisted ? 1 : t->rowsPerAivTile;
    const bool halfPrefix = !PreTwisted && realOutput && tileRows == 1 && prefix > 1;
    const int prefixSize = halfPrefix ? prefix * (Q / 2 + 1) : 0;
    const bool realPairs = !PreTwisted && PairRealLanes<J>(t, prefix, tileRows);
    const int groups = realPairs ? (prefix + 2 * J - 1) / (2 * J) : (tileRows * prefix + J - 1) / J;
    const int KB = t->kBlocks, NB = t->outBlocks, batch = t->rows, rowGroup = t->rowGroup;
    const int rootFloats = (2 * N + 511) / 512 * 512;
    const int rowFloats = packedReal ? (N + 128 + 511) / 512 * 512 : rootFloats;
    const int resultBase = rootFloats + 2 * tileRows * rowFloats + 2 * fragment;
    const int inFloats = PreTwisted ? t->complexRowStride : 2 * (N / 2 + 1);
    const bool pipeline = !PreTwisted && KB == 1 && NB == 1 && groups == 1 && t->realCubePipeline;
    __ubuf__ float arena[212 * 1024 / sizeof(float)];
    auto* roots = arena;
    auto* x = roots + rootFloats;
    auto* y = x + tileRows * rowFloats;
    auto* packed = y + tileRows * rowFloats;
    int sub = GetSubBlockIdx();
    uint32_t stageModes = 0;
    if constexpr (!PreTwisted)
        stageModes = reinterpret_cast<const __gm__ AsdSip::OpParam::C2RCubeTiling*>(t)->stageModes;
    if constexpr (!PreTwisted) {
        asc_copy_gm2ub_align(roots, rg, 1, N * 8, 0, 0, false, 0, 0, 0);
        PipeBarrier<PIPE_ALL>();
    }
    int ordinal = 0, previousRow = 0;
    const int firstPair = 2 * (GetBlockIdx() / 2) * rowGroup;
    const int pairStep = 2 * GetBlockNum() * rowGroup;
    for (int pair = firstPair; pair < batch; pair += pairStep) {
        for (int inner = 0; inner < rowGroup && pair + inner < batch; inner += tileRows) {
            // A dummy partner still acknowledges every tile.
            int row = pair + sub * rowGroup + inner;
            for (int r = 0; r < tileRows; ++r) {
                const int sourceRow = row + r < batch ? row + r : pair + inner;
                asc_copy_gm2ub_align(x + r * rowFloats, xg + int64_t(inFloats) * sourceRow, 1, inFloats * 4, 0, 0,
                                     false, 0, 0, 0);
            }
            PipeBarrier<PIPE_ALL>();
            auto* source = x;
            auto* scratch = y;
            if constexpr (!PreTwisted) {
                if (halfPrefix)
                    asc_vf_call<GatherOddPrefix>(dim3(256), x, y, N, Q, prefixSize);
                else if (realOutput)
                    asc_vf_call<fft_mixed::OddRealBoundary<true>>(dim3(256), x, y, N, 2, tileRows, rowFloats);
                else
                    asc_vf_call<fft_mixed::BatchedRealBoundary<true>>(dim3(256), x, y, roots, N, tileRows, rowFloats);
                PipeBarrier<PIPE_ALL>();
                source = y;
                scratch = x;
            }
            // The real boundary belongs outside the complete prefix + Cube FFT.
            auto* transformed = source;
            if constexpr (!PreTwisted)
                transformed = fft_mixed::ComputeTileButterfly<fft_mixed::OddStagePath::WholeRow, true>(
                    source, scratch, roots, t, tileRows, rowFloats, stageModes, prefixSize);
            auto* result = transformed == x ? y : x;
            PipeBarrier<PIPE_ALL>();
            if (pipeline) {
                // Both subblocks send and drain in the same tile order, including
                // the dummy partner. Publishing tile i+2 follows draining tile i.
                const int slot = ordinal % 2;
                auto* returns = arena + resultBase;
                auto* origin = returns + 4 * fragment + 2 * slot * J;
                if (halfPrefix)
                    asc_vf_call<Pack<J, T, true, false, false, true>>(dim3(256), transformed, roots, packed, 0, 0,
                                                                      prefix, Q, tileRows, rowFloats, 1, origin);
                else
                    asc_vf_call<Pack<J, T, true>>(dim3(256), transformed, roots, packed, 0, 0, prefix, Q, tileRows,
                                                  rowFloats, packedReal ? 2 : 1, origin);
                PipeBarrier<PIPE_ALL>();
                SendPacked(packed, fragment, slot, 0, sub, 1);
                CrossCoreSetFlag<2, PIPE_MTE3>(2 + slot);
                if (ordinal)
                    FinishC2RTile<J, T>(yg, returns, x, t, 1 - slot, previousRow, prefix, tileRows, rowFloats,
                                        realOutput);
                previousRow = row;
                ++ordinal;
                continue;
            }
            // Send the next prefix group to L1 before consuming the previous group.
            for (int i = 0; i <= groups; ++i) {
                if (i < groups) {
                    for (int k = 0; k < KB; ++k) {
                        if (realPairs) {
                            asc_vf_call<Pack<J, T, false, false, true, true>>(
                                dim3(256), transformed, roots, packed, i, k, prefix, Q, tileRows, rowFloats, 1, packed);
                        } else if (PreTwisted && splitRealOnly) {
                            asc_vf_call<Pack<J, T, false, true, false, true>>(
                                dim3(256), transformed, roots, packed, i, k, prefix, Q, tileRows, rowFloats, 1, packed);
                        } else if (halfPrefix) {
                            asc_vf_call<Pack<J, T, false, false, false, true>>(
                                dim3(256), transformed, roots, packed, i, k, prefix, Q, tileRows, rowFloats, 1, packed);
                        } else {
                            asc_vf_call<Pack<J, T, false, PreTwisted>>(dim3(256), transformed, roots, packed, i, k,
                                                                       prefix, Q, tileRows, rowFloats,
                                                                       packedReal ? 2 : 1, packed);
                        }
                        PipeBarrier<PIPE_ALL>();
                        SendPacked(packed, fragment, i % 2, k, sub, KB);
                    }
                    CrossCoreSetFlag<2, PIPE_MTE3>(2 + i % 2);
                }
                if (i > 0)
                    for (int n = 0; n < NB; ++n) {
                        CrossCoreWaitFlag<2, PIPE_V>(8 + n % 2);
                        auto* e = arena + resultBase + 2 * (n % 2) * fragment;
                        if (realPairs) {
                            asc_vf_call<Restore<J, T, false, true, true>>(dim3(256), e, e + fragment, transformed,
                                                                          result, i - 1, n, prefix, Q, tileRows,
                                                                          rowFloats);
                        } else {
                            RestoreOutput<J, T>(realOutput, e, e + fragment, transformed, result, i - 1, n, prefix, Q,
                                                tileRows, rowFloats);
                        }
                        PipeBarrier<PIPE_ALL>();
                        CrossCoreSetFlag<2, PIPE_V>(10 + n % 2);
                    }
            }
            if constexpr (PreTwisted)
                WriteSplitTile<J>(yg, result, row, batch, Q, directPrefix, realOutput);
            else
                WriteC2RTile(yg, result, t, row, tileRows, rowFloats);
        }
    }
    if (ordinal)
        FinishC2RTile<J, T>(yg, arena + resultBase, x, t, (ordinal - 1) % 2, previousRow, prefix, tileRows, rowFloats,
                            realOutput);
}

template <int J, int T>
__aicore__ inline void RunC2R(__gm__ float* x, __gm__ float* roots, __gm__ float* y, const __gm__ Tiling* t)
{
    if ASCEND_IS_AIC {
        CubeC2R<J, T, false>(roots + (2 * t->n + 7) / 8 * 8, t);
    }
    if ASCEND_IS_AIV {
        VectorC2R<J, T, false>(x, roots, y, t);
    }
}
} // namespace fft_cube_tiles
