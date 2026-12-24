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
// Whole R2C and C2R share the same real Cube images and tiling layout.
// P = D*r. The real first stage has already applied W_N^(a*u) for
// residue a modulo Q and positive residue u modulo r. Complete the
// remaining W_N^(a*(k-u)) while restoring missing residues by conjugation.
__simt_vf__ __launch_bounds__(256) inline void TwistR2CPrefix(__ubuf__ float* src, __ubuf__ float* dst,
                                                              __ubuf__ float* roots, int p, int q, int r)
{
    const int d = p / r, cols = r / 2 + 1, out = p / 2 + 1;
    for (int i = threadIdx.x; i < q * out; i += 256) {
        const int a = i / out, k = i % out, u = k % r;
        const bool conjugate = u >= cols;
        const int v = conjugate ? p - k : k;
        const int x = 2 * ((a * cols + v % r) * d + v / r);
        const int w = 2 * a * (k - u + (conjugate ? r : 0));
        const float re = src[x], im = conjugate ? -src[x + 1] : src[x + 1];
        dst[2 * i] = re * roots[w] - im * roots[w + 1];
        dst[2 * i + 1] = re * roots[w + 1] + im * roots[w];
    }
}

// A Cube pair gives frequencies p and Q-p at the same prefix lane.
// The real boundary pairs k with 16*Q-k, which can be in a different lane.
__simt_callee__ inline RowValue ReadPackedFrequency(__ubuf__ float* even, __ubuf__ float* odd, __ubuf__ float* origin,
                                                    int row, int k, int q)
{
    const int lane = row * 16 + (k & 15);
    const int p = k >> 4;
    const int halfQ = q / 2;
    const int col = p == 0 ? halfQ : (p <= halfQ ? p - 1 : q - p - 1);
    const int pos = col * 64 + lane;
    const float re = origin[2 * lane] + even[pos];
    const float im = origin[2 * lane + 1] + even[pos + 32];
    if (!p)
        return {re, im};
    if (p <= halfQ)
        return {re + odd[pos + 32], im - odd[pos]};
    return {re - odd[pos + 32], im + odd[pos]};
}

__simt_vf__ __launch_bounds__(256) inline void RestoreHalfRows(__ubuf__ float* even, __ubuf__ float* odd,
                                                               __ubuf__ float* origin, __ubuf__ float* data,
                                                               __ubuf__ float* roots, int q, int stride)
{
    const int m = 16 * q;
    for (int i = threadIdx.x; i < m; i += 256) {
        const int row = i >= m / 2;
        const int k = i - row * (m / 2);
        auto* dst = data + row * stride;
        const auto a = ReadPackedFrequency(even, odd, origin, row, k, q);
        if (k == 0) {
            const auto middle = ReadPackedFrequency(even, odd, origin, row, m / 2, q);
            dst[0] = a.re + a.im;
            dst[1] = 0.0f;
            dst[2 * m] = a.re - a.im;
            dst[2 * m + 1] = 0.0f;
            dst[m] = middle.re;
            dst[m + 1] = -middle.im;
        } else {
            const auto b = ReadPackedFrequency(even, odd, origin, row, m - k, q);
            const auto pair = fft_mixed::RestoreEvenPair(a.re, a.im, b.re, b.im, roots[2 * k], roots[2 * k + 1]);
            dst[2 * k] = pair.re;
            dst[2 * k + 1] = pair.im;
            dst[2 * (m - k)] = pair.mirrorRe;
            dst[2 * (m - k) + 1] = pair.mirrorIm;
        }
    }
}

__aicore__ inline void WriteRealTile(__gm__ float* output, __ubuf__ float* data, __ubuf__ float* scratch,
                                     __ubuf__ float* roots, const __gm__ Tiling* t, int row, int tileRows,
                                     int rowFloats, int outFloats, bool realOutput, bool restored = false)
{
    if (!realOutput && t->pass != 0 && t->n % 2) {
        asc_vf_call<fft_mixed::OddRealBoundary<false>>(dim3(256), data, scratch, t->n, t->pass, tileRows, rowFloats);
        PipeBarrier<PIPE_ALL>();
        if (t->pass == 2)
            data = scratch;
    } else if (t->pass == 1 && !restored) {
        // Restore every mirrored frequency before the real-spectrum conversion.
        const int n = t->n;
        if (t->complexRowStride && tileRows * (n / 4) >= 256)
            asc_vf_call<fft_mixed::PairedEvenOutput>(dim3(256), data, scratch, roots, n, tileRows, rowFloats);
        else
            asc_vf_call<fft_mixed::BatchedRealBoundary<false>>(dim3(256), data, scratch, roots, n, tileRows, rowFloats);
        PipeBarrier<PIPE_ALL>();
        data = scratch;
    }
    // Only adjacent output tiles can share a 32-byte block. All AIVs join
    // the barrier, including the dummy partner of an odd batch.
    const bool phased = (t->pass == 2 && t->complexRowStride == t->n && t->n % 8 != 0) ||
                        (t->pass == 1 && t->rowGroup == tileRows && t->complexRowStride != 0 &&
                         (tileRows * outFloats) % 8 != 0);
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
__aicore__ inline void FinishRealTile(__gm__ float* output, __ubuf__ float* returns, __ubuf__ float* x,
                                      __ubuf__ float* y, __ubuf__ float* roots, const __gm__ Tiling* t, int slot,
                                      int row, int prefix, int tileRows, int rowFloats, int outFloats, bool realOutput)
{
    constexpr int fragment = 2 * J * T;
    auto* even = returns + 2 * slot * fragment;
    auto* origin = returns + 4 * fragment + 2 * slot * J;
    const int q = t->tail;
    CrossCoreWaitFlag<2, PIPE_V>(8 + slot);
    const bool fused = J == 32 && T >= 32 && t->pass == 1 && tileRows == 2 && t->n == 32 * q;
    if (fused)
        asc_vf_call<RestoreHalfRows>(dim3(256), even, even + fragment, origin, x, roots, q, rowFloats);
    else
        RestoreOutput<J, T, true>(realOutput, even, even + fragment, origin, x, 0, 0, prefix, q, tileRows, rowFloats);
    PipeBarrier<PIPE_ALL>();
    WriteRealTile(output, x, y, roots, t, row, tileRows, rowFloats, outFloats, realOutput, fused);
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
__aicore__ inline void VectorRealWithArena(__gm__ float* xg, __gm__ float* rg, __gm__ float* yg, const __gm__ Tiling* t,
                                           __ubuf__ float* arena, int directPrefix = 0, bool splitRealOnly = false)
{
    constexpr int fragment = 2 * J * T;
    const int N = t->n, Q = t->tail, pass = t->pass;
    const bool packedReal = !PreTwisted && N % 2 == 0;
    const bool oddReal = !PreTwisted && N % 2;
    const bool realOutput = PreTwisted ? splitRealOnly : pass == 2 && oddReal;
    const int prefix = (packedReal ? N / 2 : N) / Q;
    const int tileRows = PreTwisted ? 1 : t->rowsPerAivTile;
    const bool halfPrefix = !PreTwisted && realOutput && tileRows == 1 && prefix > 1;
    const int prefixSize = halfPrefix ? prefix * (Q / 2 + 1) : 0;
    uint32_t stageModes = 0;
    if constexpr (!PreTwisted)
        stageModes = reinterpret_cast<const __gm__ AsdSip::OpParam::C2RCubeTiling*>(t)->stageModes;
    const bool halfSpectrum = !PreTwisted && pass == 1 && (stageModes & AsdSip::OpParam::R2C_HALF_PREFIX);
    const bool forwardFold = halfSpectrum && (stageModes & AsdSip::OpParam::C2R_FOLDED_VEC);
    const int firstR = forwardFold ? t->radix[t->oddStages - 1] : 1;
    const int workSize = forwardFold ? N / firstR * (firstR / 2 + 1) : prefixSize;
    const bool realPairs = !PreTwisted && PairRealLanes<J>(t, prefix, tileRows);
    const int groups = halfSpectrum ? (prefix / 2 + J) / J :
                       realPairs    ? (prefix + 2 * J - 1) / (2 * J) :
                                      (tileRows * prefix + J - 1) / J;
    const int KB = t->kBlocks, NB = t->outBlocks, batch = t->rows, rowGroup = t->rowGroup;
    const int rootFloats = (2 * N + 511) / 512 * 512;
    const int rowFloats = packedReal ? (N + 128 + 511) / 512 * 512 : rootFloats;
    const int resultBase = rootFloats + 2 * tileRows * rowFloats + 2 * fragment;
    const int spectrumFloats = 2 * (N / 2 + 1);
    const int inFloats = PreTwisted ? t->complexRowStride : pass == 1 ? N : spectrumFloats;
    const int outFloats = pass == 1 ? spectrumFloats : N;
    const bool pipeline = !PreTwisted && KB == 1 && NB == 1 && groups == 1 && t->realCubePipeline;
    auto* roots = arena;
    auto* x = roots + rootFloats;
    auto* y = x + tileRows * rowFloats;
    auto* packed = y + tileRows * rowFloats;
    int sub = GetSubBlockIdx();
    if constexpr (!PreTwisted) {
        asc_copy_gm2ub_align(roots, rg, 1, N * 8, 0, 0, false, 0, 0, 0);
        PipeBarrier<PIPE_ALL>();
    }
    int ordinal = 0, previousRow = 0;
    const int firstPair = 2 * (GetBlockIdx() / 2) * rowGroup;
    const int pairStep = 2 * GetBlockNum() * rowGroup;
    // Refill x while restoring into y. Finish waits for SendPacked before
    // reusing its two fragments for the two forward half-spectrum rows.
    const bool prefetch = J == 32 && T >= 32 && pipeline && packedReal && tileRows == 2 && prefix == 16 &&
                          N + 2 <= fragment;
    const bool fusePack = prefetch && N == 32 * Q && Q / 2 < T;
    const int pitch = prefetch && rowFloats > fragment ? fragment : rowFloats;
    for (int pair = firstPair; pair < batch; pair += pairStep) {
        for (int inner = 0; inner < rowGroup && pair + inner < batch; inner += tileRows) {
            // A dummy partner still acknowledges every tile.
            int row = pair + sub * rowGroup + inner;
            if (prefetch) {
                if (!ordinal) {
                    LoadRealPair(x, xg, row, pair + inner, batch, inFloats, rowFloats);
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                for (int r = 0; r < tileRows; ++r) {
                    const int sourceRow = row + r < batch ? row + r : pair + inner;
                    asc_copy_gm2ub_align(x + r * rowFloats, xg + int64_t(inFloats) * sourceRow, 1, inFloats * 4, 0, 0,
                                         false, 0, 0, 0);
                }
                PipeBarrier<PIPE_ALL>();
            }
            auto* source = x;
            auto* scratch = y;
            if (oddReal || pass == 2) {
                if (forwardFold && firstR == prefix)
                    asc_vf_call<fft_mixed::ForwardRealPairs>(dim3(256), x, y, roots, N / firstR, firstR);
                else if (forwardFold)
                    asc_vf_call<fft_mixed::ForwardRealFirst>(dim3(256), x, y, roots, N / firstR, firstR, 1, rowFloats);
                else if (halfPrefix)
                    asc_vf_call<GatherOddPrefix>(dim3(256), x, y, N, Q, prefixSize);
                else if (oddReal)
                    asc_vf_call<fft_mixed::OddRealBoundary<true>>(dim3(256), x, y, N, pass, tileRows, rowFloats);
                else
                    asc_vf_call<fft_mixed::BatchedRealBoundary<true>>(dim3(256), x, y, roots, N, tileRows, rowFloats);
                PipeBarrier<PIPE_ALL>();
                source = y;
                scratch = x;
            }
            // The real boundary belongs outside the complete prefix + Cube FFT.
            auto* transformed = source;
            if constexpr (!PreTwisted)
                transformed = CubePrefix<J, T, true>(source, scratch, roots, t, tileRows, rowFloats, stageModes,
                                                     workSize, false, fusePack);
            if (forwardFold && firstR != prefix) {
                auto* compact = transformed == x ? y : x;
                PipeBarrier<PIPE_V>();
                asc_vf_call<TwistR2CPrefix>(dim3(256), transformed, compact, roots, prefix, Q, firstR);
                transformed = compact;
            }
            auto* result = transformed == x ? y : x;
            PipeBarrier<PIPE_ALL>();
            if (pipeline) {
                // Both subblocks send and drain in the same tile order, including
                // the dummy partner. Publishing tile i+2 follows draining tile i.
                const int slot = ordinal % 2;
                auto* returns = arena + resultBase;
                auto* origin = returns + 4 * fragment + 2 * slot * J;
                if (fusePack)
                    asc_vf_call<PackPrefix4<T>>(dim3(256), transformed, roots, packed, origin, Q, rowFloats,
                                                int(t->inverse));
                else if (halfPrefix)
                    asc_vf_call<Pack<J, T, true, false, false, true>>(dim3(256), transformed, roots, packed, 0, 0,
                                                                      prefix, Q, tileRows, rowFloats, 1, origin);
                else
                    asc_vf_call<Pack<J, T, true>>(dim3(256), transformed, roots, packed, 0, 0, prefix, Q, tileRows,
                                                  rowFloats, packedReal ? 2 : 1, origin);
                PipeBarrier<PIPE_ALL>();
                SendPacked(packed, fragment, slot, 0, sub, 1);
                CrossCoreSetFlag<2, PIPE_MTE3>(2 + slot);
                if (prefetch) {
                    const int64_t next = inner + 2 < rowGroup ? int64_t(pair) + inner + 2 : int64_t(pair) + pairStep;
                    if (next < batch)
                        LoadRealPair(x, xg, int(next) + sub * rowGroup, int(next), batch, inFloats, rowFloats);
                }
                if (ordinal)
                    FinishRealTile<J, T>(yg, returns, prefetch ? y : x, prefetch ? packed : y, roots, t, 1 - slot,
                                         previousRow, prefix, tileRows, pitch, outFloats, realOutput);
                else if (prefetch)
                    PipeBarrier<PIPE_ALL>();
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
                        } else if (forwardFold) {
                            asc_vf_call<Pack<J, T, false, true>>(dim3(256), transformed, roots, packed, i, k,
                                                                 prefix / 2 + 1, Q, 1, rowFloats, 1, packed);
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
                        if (halfSpectrum) {
                            asc_vf_call<Restore<J, T, false, false, false, true>>(dim3(256), e, e + fragment,
                                                                                  transformed, result, i - 1, n, prefix,
                                                                                  Q, tileRows, rowFloats);
                        } else if (realPairs) {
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
                WriteRealTile(yg, result, transformed, roots, t, row, tileRows, rowFloats, outFloats, realOutput);
        }
    }
    if (ordinal)
        FinishRealTile<J, T>(yg, arena + resultBase, x, y, roots, t, (ordinal - 1) % 2, previousRow, prefix, tileRows,
                             rowFloats, outFloats, realOutput);
}
template <int J, int T, bool PreTwisted>
__aicore__ inline void VectorC2R(__gm__ float* xg, __gm__ float* rg, __gm__ float* yg, const __gm__ Tiling* t,
                                 int directPrefix = 0, bool splitRealOnly = false)
{
    __ubuf__ float arena[212 * 1024 / sizeof(float)];
    VectorRealWithArena<J, T, PreTwisted>(xg, rg, yg, t, arena, directPrefix, splitRealOnly);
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
