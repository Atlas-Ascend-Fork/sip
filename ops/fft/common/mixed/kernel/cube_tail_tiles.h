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
#include "row_fft.h"
namespace fft_cube_tiles {
using Tiling = AsdSip::OpParam::MixedCommonTiling;
using namespace AscendC;
// A missing row still participates in the AIV pair. Read the group's
// first valid row in its place, just like the non-pipelined path.
__aicore__ inline void LoadRealPair(__ubuf__ float* dst, __gm__ float* input, int row, int fallback, int batch,
                                    int width, int stride)
{
    if (row < batch - 1) {
        asc_copy_gm2ub_align(dst, input + int64_t(row) * width, 2, width * 4, 0, 0, false, 0, width * 4, stride * 4);
    } else {
        const int first = row < batch ? row : fallback;
        asc_copy_gm2ub_align(dst, input + int64_t(first) * width, 1, width * 4, 0, 0, false, 0, 0, 0);
        asc_copy_gm2ub_align(dst + stride, input + int64_t(fallback) * width, 1, width * 4, 0, 0, false, 0, 0, 0);
    }
}

struct RowValue {
    float re, im;
};

// w is the float offset of frequency k. At k=0 only the real parts of
// DC and Nyquist enter the packed row. Preserve BatchedRealBoundary's
// scaling before sums that could overflow and subsequently cancel.
__simt_callee__ inline RowValue UnpackHermitian(float ar, float ai, float br, float bi, __ubuf__ float* roots, int w)
{
    if (w == 0)
        return {ar + br, ar - br};
    constexpr float limit = __FLT_MAX__ / 8.0f;
    const bool large = ar > limit || ar < -limit || ai > limit || ai < -limit || br > limit || br < -limit ||
                       bi > limit || bi < -limit;
    const float scale = large ? 0.125f : 1.0f;
    const float factor = large ? 8.0f : 1.0f;
    const float xr = ar * scale, xi = ai * scale, yr = br * scale, yi = bi * scale;
    const float dr = xr - yr, di = xi + yi;
    const float wr = roots[w], wi = roots[w + 1];
    return {factor * (xr + yr - wr * di - wi * dr), factor * (xi - yi + wr * dr - wi * di)};
}

// A packed real row of length 32*Q has 16*Q complex values. Two rows fill
// the 32 lanes. The first radix-4 pass reads four quarters, the second
// uses every (N/16)-th root and leaves the layout expected by Pack.
template <bool First, bool Unpack = false>
__simt_vf__ __launch_bounds__(256) inline void RealPrefix4(__ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* tw,
                                                           int q, int stride, int inverse)
{
    constexpr int pitch = First ? 1 : 4;
    for (int i = threadIdx.x; i < 8 * q; i += 256) {
        const int row = i >= 4 * q;
        const int local = i - row * 4 * q;
        const int j = local & (pitch - 1);
        const int offset = row * stride + 2 * ((local - j) * 4 + j);
        float re[4], im[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int pos = row * stride + 2 * (local + t * 4 * q);
            const float xr = a[pos], xi = a[pos + 1];
            if constexpr (Unpack) {
                const int w = 2 * (local + t * 4 * q);
                const int other = row * stride + 32 * q - w;
                const auto value = UnpackHermitian(xr, xi, a[other], a[other + 1], tw, w);
                re[t] = value.re;
                im[t] = value.im;
            } else if (First || t == 0) {
                re[t] = xr;
                im[t] = xi;
            } else {
                const int h = 4 * q * j * t;
                re[t] = xr * tw[h] - xi * tw[h + 1];
                im[t] = xr * tw[h + 1] + xi * tw[h];
            }
        }
        const float er = re[0] + re[2], ei = im[0] + im[2];
        const float orr = re[1] + re[3], oi = im[1] + im[3];
        const float dr = re[0] - re[2], di = im[0] - im[2];
        const float sign = inverse ? 1.0f : -1.0f;
        const float sr = sign * (re[3] - re[1]), si = sign * (im[3] - im[1]);
        b[offset] = er + orr;
        b[offset + 1] = ei + oi;
        b[offset + 2 * pitch] = dr + si;
        b[offset + 2 * pitch + 1] = di - sr;
        b[offset + 4 * pitch] = er - orr;
        b[offset + 4 * pitch + 1] = ei - oi;
        b[offset + 6 * pitch] = dr - si;
        b[offset + 6 * pitch + 1] = di + sr;
    }
}

struct FourBins {
    RowValue bin[4];
};

__simt_callee__ inline FourBins SecondRadix4(__ubuf__ float* src, __ubuf__ float* roots, int q, int p, int j,
                                             float sign)
{
    float re[4], im[4];
    const int base = 2 * (4 * p + j);
    re[0] = src[base];
    im[0] = src[base + 1];
#pragma unroll
    for (int t = 1; t < 4; ++t) {
        const int pos = base + 8 * q * t;
        const float xr = src[pos], xi = src[pos + 1];
        const int h = 4 * q * j * t;
        re[t] = xr * roots[h] - xi * roots[h + 1];
        im[t] = xr * roots[h + 1] + xi * roots[h];
    }
    const float er = re[0] + re[2], ei = im[0] + im[2];
    const float orr = re[1] + re[3], oi = im[1] + im[3];
    const float dr = re[0] - re[2], di = im[0] - im[2];
    const float sr = sign * (re[3] - re[1]), si = sign * (im[3] - im[1]);
    return {{{er + orr, ei + oi}, {dr + si, di - sr}, {er - orr, ei - oi}, {dr - si, di + sr}}};
}

__simt_callee__ inline RowValue TwistBin(RowValue z, __ubuf__ float* roots, int w)
{
    return {z.re * roots[w] - z.im * roots[w + 1], z.re * roots[w + 1] + z.im * roots[w]};
}

// Each thread produces lanes j, j+4, j+8 and j+12 for both p and Q-p.
// The first unused Cube column also computes the origin for the return slot.
template <int T>
__simt_vf__ __launch_bounds__(256) inline void PackPrefix4(__ubuf__ float* src, __ubuf__ float* roots,
                                                           __ubuf__ float* packed, __ubuf__ float* origin, int q,
                                                           int stride, int inverse)
{
    constexpr int fragment = 64 * T;
    const float sign = inverse ? 1.f : -1.f;
    for (int i = threadIdx.x; i < 8 * T; i += 256) {
        const int j = i & 3, row = (i >> 2) & 1, col = i >> 3;
        const int p = col + 1;
        const int base = row * 16 * T + (col / 8) * 128 + j * 8 + (col & 7);
        auto* data = src + row * stride;
        if (col == q / 2) {
            const auto dc = SecondRadix4(data, roots, q, 0, j, sign);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int o = 2 * (row * 16 + j + 4 * t);
                origin[o] = dc.bin[t].re;
                origin[o + 1] = dc.bin[t].im;
            }
        }
        FourBins left, right;
        if (p <= q / 2) {
            left = SecondRadix4(data, roots, q, p, j, sign);
            right = SecondRadix4(data, roots, q, q - p, j, sign);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int u = j + 4 * t, pos = base + 32 * t;
            RowValue a{}, b{};
            if (p <= q / 2) {
                a = TwistBin(left.bin[t], roots, 4 * p * u);
                b = TwistBin(right.bin[t], roots, 4 * (q - p) * u);
            }
            packed[pos] = a.re + b.re;
            packed[pos + 32 * T] = a.im + b.im;
            packed[pos + fragment] = a.re - b.re;
            packed[pos + fragment + 32 * T] = a.im - b.im;
        }
    }
}

template <int J, int T, bool Planned = false>
__aicore__ inline __ubuf__ float* CubePrefix(__ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* roots,
                                             const __gm__ Tiling* t, int rows, int stride, uint32_t modes = 0,
                                             int size = 0, bool unpack = false, bool fusePack = false)
{
    if constexpr (J == 32 && T >= 32) {
        if (t->pass != 0 && rows == 2 && t->realCubePipeline && t->n == 32 * t->tail) {
            if (unpack)
                asc_vf_call<RealPrefix4<true, true>>(dim3(256), a, b, roots, int(t->tail), stride, 1);
            else
                asc_vf_call<RealPrefix4<true>>(dim3(256), a, b, roots, int(t->tail), stride, int(t->inverse));
            PipeBarrier<PIPE_V>();
            if (fusePack)
                return b;
            asc_vf_call<RealPrefix4<false>>(dim3(256), b, a, roots, int(t->tail), stride, int(t->inverse));
            PipeBarrier<PIPE_V>();
            return a;
        }
    }
    return fft_mixed::ComputeTileButterfly<fft_mixed::OddStagePath::WholeRow, Planned>(a, b, roots, t, rows, stride,
                                                                                       modes, size);
}

// Each AIV owns one half of the rows of both cosine and sine products.
constexpr FixpipeConfig dnUb = {CO2Layout::COLUMN_MAJOR, true};
// A whole odd C2R row only consumes the real part of the inverse transform.
// Use the second half of each AIV's fragment for another J prefix lanes.
template <int J>
__aicore__ inline bool PairRealLanes(const __gm__ Tiling* t, int prefix, int tileRows)
{
    return t->pass == 2 && (t->n & 1) && tileRows == 1 && prefix > J && !t->realCubePipeline;
}
// Keep residues 0..Q/2 in each of the P rows. The source is a half spectrum.
__simt_vf__ __launch_bounds__(256) inline void GatherOddPrefix(__ubuf__ float* src, __ubuf__ float* dst, int n, int q,
                                                               int size)
{
    const int cols = q / 2 + 1;
    for (int i = threadIdx.x; i < size; i += 256) {
        const int k = (i / cols) * q + i % cols;
        const int j = k <= n / 2 ? k : n - k;
        dst[2 * i] = src[2 * j];
        dst[2 * i + 1] = k == 0 ? 0.f : (k == j ? src[2 * j + 1] : -src[2 * j + 1]);
    }
}
template <int J, int T, bool SaveOrigin = false, bool PreTwisted = false, bool RealPairs = false,
          bool HalfPrefix = false>
__simt_vf__ __launch_bounds__(256) inline void Pack(__ubuf__ float* y, __ubuf__ float* roots, __ubuf__ float* packed,
                                                    int group, int block, int prefix, int Q, int rows, int rowStride,
                                                    int rootStep, __ubuf__ float* origin)
{
    constexpr int MH = 2 * J, fragment = MH * T;
    const int H = Q / 2;
    if constexpr (SaveOrigin) {
        // A whole tile has rows * prefix <= J. Only these values are still
        // needed from the prefix after its two packed matrices reach L1.
        const int lane = threadIdx.x;
        if (lane < rows * prefix) {
            const int row = rows == 1 ? 0 : lane / prefix;
            const int pos = row * rowStride + 2 * (lane - row * prefix);
            origin[2 * lane] = y[pos];
            origin[2 * lane + 1] = y[pos + 1];
        }
    }
    constexpr int lanes = RealPairs ? MH : J;
    for (int i = threadIdx.x; i < lanes * T; i += 256) {
        int j = i % lanes, k = i / lanes, p = block * T + k + 1, lane = group * lanes + j;
        float sr = 0, si = 0, dr = 0, di = 0;
        if (p <= H && lane < rows * prefix) {
            const int row = rows == 1 ? 0 : lane / prefix, u = lane - row * prefix;
            auto* src = y + row * rowStride;
            int l = 2 * (p * prefix + u), m = 2 * ((Q - p) * prefix + u);
            float lr, li, mr, mi;
            if constexpr (PreTwisted) {
                lr = src[l];
                li = src[l + 1];
                if constexpr (HalfPrefix) {
                    mr = lr;
                    mi = -li;
                } else {
                    mr = src[m];
                    mi = src[m + 1];
                }
            } else {
                // Packed even real rows use every second root; full-length FFTs use every root.
                int w = 2 * rootStep * p * u, v = 2 * rootStep * (Q - p) * u;
                lr = src[l] * roots[w] - src[l + 1] * roots[w + 1];
                li = src[l] * roots[w + 1] + src[l + 1] * roots[w];
                if constexpr (HalfPrefix) {
                    // After the crossing twiddle Z[Q-p,u] = conj(Z[p,u]).
                    mr = lr;
                    mi = -li;
                } else {
                    mr = src[m] * roots[v] - src[m + 1] * roots[v + 1];
                    mi = src[m] * roots[v + 1] + src[m + 1] * roots[v];
                }
            }
            sr = lr + mr;
            si = li + mi;
            dr = lr - mr;
            di = li - mi;
        }
        // L0A expects a 16-row by 8-column inner block, with real lanes first.
        int real = (j / 16) * 16 * T + (k / 8) * 128 + (j % 16) * 8 + k % 8;
        packed[real] = sr;
        if constexpr (RealPairs) {
            packed[fragment + real] = di;
        } else {
            int imag = ((J + j) / 16) * 16 * T + (k / 8) * 128 + ((J + j) % 16) * 8 + k % 8;
            packed[imag] = si;
            packed[fragment + real] = dr;
            packed[fragment + imag] = di;
        }
    }
}
// Reuse the already twisted pair sums. For these plans each K block is full and every
// returned Cube column is a nonzero frequency. Accumulate DC separately across K blocks.
template <int J, int T>
__simt_vf__ __launch_bounds__(256) inline void ReduceDc(__ubuf__ float* packed, __ubuf__ float* y, __ubuf__ float* dst,
                                                        int group, int block, int prefix)
{
    const int c = threadIdx.x;
    const int lane = group * J + c % J;
    if (c < 2 * J && lane < prefix) {
        const int idx = 2 * lane + c / J;
        const int from = (c / 16) * 16 * T + (c % 16) * 8;
        float acc = block ? dst[idx] : y[idx];
        for (int i = 0; i < T; i += 8) {
            auto* x = packed + from + (i / 8) * 128;
            acc += ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
        }
        dst[idx] = acc;
    }
}
template <int J, int T, bool CompactOrigin = false, bool RealOutput = false, bool RealPairs = false,
          bool HalfSpectrum = false>
__simt_vf__ __launch_bounds__(256) inline void Restore(__ubuf__ float* even, __ubuf__ float* odd, __ubuf__ float* y,
                                                       __ubuf__ float* x, int group, int block, int prefix, int Q,
                                                       int rows, int rowStride)
{
    constexpr int MH = 2 * J;
    const int H = Q / 2;
    constexpr int lanes = RealPairs ? MH : J;
    for (int i = threadIdx.x; i < lanes * T; i += 256) {
        int j = i % lanes, q = block * T + i / lanes, lane = group * lanes + j, pos = (i / lanes) * MH + j;
        if (q > H || lane >= rows * prefix)
            continue;
        if constexpr (HalfSpectrum) {
            if (lane > prefix / 2)
                continue;
        }
        const int row = rows == 1 ? 0 : lane / prefix, u = lane - row * prefix;
        auto* src = y + row * (CompactOrigin ? 2 * prefix : rowStride);
        auto* dst = x + row * rowStride;
        if constexpr (RealOutput) {
            const float re = src[2 * u] + even[pos];
            if (q == H) {
                dst[u] = re;
            } else {
                const float delta = odd[pos + (RealPairs ? 0 : J)];
                dst[(q + 1) * prefix + u] = re + delta;
                dst[(Q - 1 - q) * prefix + u] = re - delta;
            }
            continue;
        }
        float re = src[2 * u] + even[pos], im = src[2 * u + 1] + even[pos + J];
        // The extra cosine column sums the pairs for DC.
        if (q == H) {
            dst[2 * u] = re;
            dst[2 * u + 1] = im;
            continue;
        }
        int k = 2 * ((q + 1) * prefix + u), l = 2 * ((Q - 1 - q) * prefix + u);
        dst[k] = re + odd[pos + J];
        dst[k + 1] = im - odd[pos];
        if constexpr (HalfSpectrum) {
            // conjugate X[(Q-q-1)P+u] directly into X[(q+1)P-u].
            // u=0 would duplicate the positive-frequency result just stored.
            if (u != 0) {
                l = 2 * ((q + 1) * prefix - u);
                dst[l] = re - odd[pos + J];
                dst[l + 1] = -im - odd[pos];
            }
        } else {
            dst[l] = re - odd[pos + J];
            dst[l + 1] = im + odd[pos];
        }
    }
}
template <int J, int T, bool CompactOrigin = false>
__aicore__ inline void RestoreOutput(bool realOutput, __ubuf__ float* even, __ubuf__ float* odd, __ubuf__ float* origin,
                                     __ubuf__ float* result, int group, int block, int prefix, int q, int rows,
                                     int stride)
{
    if (realOutput)
        asc_vf_call<Restore<J, T, CompactOrigin, true>>(dim3(256), even, odd, origin, result, group, block, prefix, q,
                                                        rows, stride);
    else
        asc_vf_call<Restore<J, T, CompactOrigin>>(dim3(256), even, odd, origin, result, group, block, prefix, q, rows,
                                                  stride);
}
__aicore__ inline int InputOffset(int slot, int k, int stage, int sub, int KB, int fragment)
{
    return ((((slot * KB + k) * 2 + stage) * 2 + sub) * fragment) * sizeof(float);
}
template <int T>
__aicore__ inline void MoveWeightToL0B(LocalTensor<float> b0, LocalTensor<float> b1)
{
    for (int i = 0; i < T / 16; ++i)
        LoadDataWithTranspose(b0[i * 128], b1[i * 256],
                              LoadData2dTransposeParams(0, T / 16, T / 16, T / 8 - 1, T / 16 - 1, inc));
}
template <int T>
__aicore__ inline void LoadWeightTile(LocalTensor<float> b0, LocalTensor<float> b1, GlobalTensor<float> weights)
{
    DataCopy(b1, weights, Nd2NzParams(T / 16, 16, T, 16 * T, T, 16, 1, 16 * T));
    PipeBarrier<PIPE_ALL>();
    MoveWeightToL0B<T>(b0, b1);
}
template <int J, int T>
__aicore__ inline void LoadInput(LocalTensor<float> a0, int slot, int k, int stage, int kb)
{
    constexpr int M = 4 * J;
    LocalTensor<float> a1(TPosition::A1, InputOffset(slot, k, stage, 0, kb, 2 * J * T), M * T);
    for (int i = 0; i < M / 16; ++i)
        LoadData(a0[i * 128], a1[i * 16 * T], LoadData2dParams(0, T / 8, 1, 0, M / 16 - 1, false, inc));
}
template <int J, int T, bool StageRows = false, bool Preplanned = false, bool C2CResidentWeights = false,
          bool GroupPipeline = false, bool CacheWeights = false, bool CacheC2R = false, bool WholeC2R = false>
__aicore__ inline void Cube(__gm__ float* wg, const __gm__ Tiling* t,
                            const __gm__ AsdSip::OpParam::C2CFusedSchedule* schedule = nullptr)
{
    constexpr int MH = 2 * J, M = 2 * MH, fragment = MH * T;
    const int N = t->n, Q = t->tail;
    const bool packedReal = t->pass != 0 && N % 2 == 0;
    const int fftSize = packedReal ? N / 2 : N, prefix = Preplanned ? schedule->prefix : fftSize / Q;
    const int tileRows = Preplanned   ? schedule->tileRows :
                         StageRows    ? t->rowsPerAivTile :
                         t->pass == 0 ? 1 :
                                        t->rowsPerAivTile;
    const bool halfSpectrum = WholeC2R && t->pass == 1 &&
                              (reinterpret_cast<const __gm__ AsdSip::OpParam::C2RCubeTiling*>(t)->stageModes &
                               AsdSip::OpParam::R2C_HALF_PREFIX);
    const bool realPairs = CacheC2R && !Preplanned && PairRealLanes<J>(t, prefix, tileRows);
    const int groups = Preplanned   ? schedule->groups :
                       halfSpectrum ? (prefix / 2 + J) / J :
                       realPairs    ? (prefix + 2 * J - 1) / (2 * J) :
                                      (tileRows * prefix + J - 1) / J;
    const int KB = t->kBlocks, NB = t->outBlocks, batch = t->rows, rowGroup = t->rowGroup;
    const int rootFloats = Preplanned ? schedule->rootFloats : (2 * N + 511) / 512 * 512;
    const int rowFloats = Preplanned ? schedule->stride : packedReal ? (N + 128 + 511) / 512 * 512 : rootFloats;
    const int resultBase = Preplanned ? schedule->resultBase : rootFloats + 2 * tileRows * rowFloats + 2 * fragment;
    GlobalTensor<float> weights;
    weights.SetGlobalBuffer(wg);
    const int weightStart = CacheWeights ? InputOffset(2, 0, 0, 0, KB, fragment) : 128 * 1024;
    constexpr int weightCapacity = 128 * 1024 / sizeof(float);
    const int weightTiles = 2 * NB * KB;
    LocalTensor<float> b1(TPosition::B1, weightStart,
                          CacheC2R ? weightCapacity : (CacheWeights ? weightTiles : 1) * T * T);
    constexpr int weightStride = 4096; // One L0B slot, as in the direct C2C kernel.
    static_assert(T * T <= weightStride);
    LocalTensor<float> b0(TPosition::B2, 0, 2 * weightStride);
    constexpr int inputFloats = M * T;
    constexpr int l0aFloats = 64 * 1024 / sizeof(float);
    LocalTensor<float> a0(TPosition::A2, 0, CacheWeights || CacheC2R ? l0aFloats : inputFloats);
    LocalTensor<float> c(TPosition::CO1, 0, M * T);
    SetLoadDataPaddingValue<float>(0);
    SetAtomicNone();
    const bool residentWeights = (t->pass != 0 || C2CResidentWeights) && KB == 1 && NB == 1;
    const bool groupPipeline = GroupPipeline && t->pass == 0 && KB == 1 && NB == 1;
    // Weight residency does not enable the real-only cross-row protocol for C2C.
    const bool pipeline = t->pass != 0 && residentWeights && groups == 1 && t->realCubePipeline;
    int ordinal = 0;
    const int firstPair = Preplanned ? schedule->blocks[GetBlockIdx()].start : 2 * GetBlockIdx() * rowGroup;
    const int pairStep = Preplanned ? schedule->pairStep : 2 * GetBlockNum() * rowGroup;
    // All output columns of the current group use the same two sets of K inputs.
    // Keep each panel until the next group, even on AICs with only one group.
    const bool reuseInput = CacheC2R && NB > 1 && KB <= l0aFloats / (2 * inputFloats);
    const bool reuse = groups > 1 || batch - firstPair > pairStep ||
                       (tileRows < rowGroup && batch - firstPair > tileRows);
    // L1 holds both stages. L0B only needs the K panels of one stage and output block.
    const bool weightsFit = weightTiles <= weightCapacity / (T * T);
    // For a real tail, NB >= KB. Three K blocks need at least 2 * 3 * 3 weight tiles.
    // Keep one- and two-block tails and split kernels on the original loop.
    constexpr int minBlocks = 3;
    constexpr bool canBatch = WholeC2R && 2 * minBlocks * minBlocks * T * T <= weightCapacity;
    const bool batchK = canBatch && reuseInput && KB >= minBlocks && NB >= KB && KB <= 2 * weightStride / (T * T) &&
                        weightsFit;
    // In standalone R2C a merged group may exhaust this AIC's work.
    // Still load the weight panels in one transfer when they fit in L1.
    const bool plannedR2C = WholeC2R && t->pass == 1 && t->complexRowStride != 0;
    const bool cacheBlocked = CacheC2R && !residentWeights && (reuse || batchK || plannedR2C) && weightsFit;
    if (CacheWeights || cacheBlocked) {
        // Tiles are already consecutive in [stage, output block, K block] order.
        DataCopy(b1, weights, Nd2NzParams(weightTiles * (T / 16), 16, T, 16 * T, T, 16, 1, 16 * T));
        PipeBarrier<PIPE_ALL>();
    } else if (residentWeights) {
        for (int stage = 0; stage < 2; ++stage) {
            LoadWeightTile<T>(b0[stage * weightStride], b1, weights[stage * T * T]);
            PipeBarrier<PIPE_ALL>();
        }
    }
    for (int pair = firstPair; pair < batch; pair += pairStep) {
        for (int inner = 0; inner < rowGroup && pair + inner < batch; inner += tileRows, ++ordinal) {
            for (int g = 0; g < groups; ++g) {
                const int inputSlot = pipeline ? ordinal % 2 : g % 2;
                CrossCoreWaitFlag<2, PIPE_MTE1>(2 + inputSlot);
                for (int n = 0; n < NB; ++n) {
                    const int outputSlot = pipeline || groupPipeline ? inputSlot : n % 2;
                    if (groupPipeline && g >= 2)
                        CrossCoreWaitFlag<2, PIPE_FIX>(10 + outputSlot);
                    if (n >= 2)
                        CrossCoreWaitFlag<2, PIPE_FIX>(10 + n % 2);
                    for (int stage = 0; stage < 2; ++stage) {
                        if (CacheWeights || batchK) {
                            // L0A is indexed by (stage, k) and is valid for all output blocks.
                            // L0B holds just this output block and stage, one tile per k.
                            const int aStart = stage * KB * inputFloats;
                            const int bStart = (stage * NB + n) * KB * T * T;
                            for (int k = 0; k < KB; ++k) {
                                MoveWeightToL0B<T>(b0[k * T * T], b1[bStart + k * T * T]);
                                if (n == 0)
                                    LoadInput<J, T>(a0[aStart + k * inputFloats], inputSlot, k, stage, KB);
                            }
                            PipeBarrier<PIPE_ALL>();
                            for (int k = 0; k < KB; ++k)
                                Mmad(c, a0[aStart + k * inputFloats], b0[k * T * T],
                                     MmadParams(M, T, T, 0, false, k == 0));
                            PipeBarrier<PIPE_ALL>();
                        } else {
                            for (int k = 0; k < KB; ++k) {
                                if (!residentWeights) {
                                    const int offset = ((stage * NB + n) * KB + k) * T * T;
                                    if (cacheBlocked)
                                        MoveWeightToL0B<T>(b0, b1[offset]);
                                    else
                                        LoadWeightTile<T>(b0, b1, weights[offset]);
                                }
                                const int aOffset = reuseInput ? (stage * KB + k) * inputFloats : 0;
                                if (!reuseInput || n == 0)
                                    LoadInput<J, T>(a0[aOffset], inputSlot, k, stage, KB);
                                PipeBarrier<PIPE_ALL>();
                                Mmad(c, a0[aOffset], b0[residentWeights ? stage * weightStride : 0],
                                     MmadParams(M, T, T, 0, false, k == 0));
                                PipeBarrier<PIPE_ALL>();
                            }
                        }
                        LocalTensor<float> recv(TPosition::VECOUT,
                                                (resultBase + (2 * outputSlot + stage) * fragment) * sizeof(float),
                                                fragment);
                        FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fp;
                        fp.nSize = T;
                        fp.mSize = MH;
                        fp.srcStride = M;
                        fp.dstStride = MH;
                        fp.quantPre = QuantMode_t::NoQuant;
                        fp.params.dnNum = 1;
                        fp.params.srcNzC0Stride = 1;
                        fp.params.srcNzMatrixStride = 0;
                        fp.params.dstDnMatrixStride = 0;
                        fp.subBlockId = 0;
                        Fixpipe<float, float, dnUb>(recv, c, fp);
                        fp.subBlockId = 1;
                        Fixpipe<float, float, dnUb>(recv, c[MH * 16], fp);
                        PipeBarrier<PIPE_ALL>();
                    }
                    CrossCoreSetFlag<2, PIPE_FIX>(8 + outputSlot);
                }
                if (!pipeline && !groupPipeline) {
                    for (int n = NB - 2; n < NB; ++n)
                        if (n >= 0)
                            CrossCoreWaitFlag<2, PIPE_FIX>(10 + n % 2);
                }
            }
            if (groupPipeline) {
                for (int g = groups > 2 ? groups - 2 : 0; g < groups; ++g)
                    CrossCoreWaitFlag<2, PIPE_FIX>(10 + g % 2);
            }
        }
    }
}
__aicore__ inline void SendPacked(__ubuf__ float* packed, int fragment, int slot, int k, int sub, int kBlocks)
{
    for (int stage = 0; stage < 2; ++stage) {
        LocalTensor<float> dst(TPosition::A1, InputOffset(slot, k, stage, sub, kBlocks, fragment), fragment);
        asc_copy_ub2l1((__cbuf__ float*)dst.GetPhyAddr(), packed + stage * fragment, fragment * sizeof(float));
    }
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void WriteTile(__gm__ float* output, __ubuf__ float* data, __ubuf__ float* scratch,
                                 __ubuf__ float* roots, const __gm__ Tiling* t, int row, int tileRows, int rowFloats,
                                 int outFloats)
{
    if (t->pass != 0 && t->n % 2) {
        asc_vf_call<fft_mixed::OddRealBoundary<false>>(dim3(256), data, scratch, t->n, t->pass, tileRows, rowFloats);
        PipeBarrier<PIPE_ALL>();
        if (t->pass == 2)
            data = scratch;
    } else if (t->pass == 1) {
        // Restore every mirrored frequency before the real-spectrum conversion.
        const int n = t->n;
        asc_vf_call<fft_mixed::BatchedRealBoundary<false>>(dim3(256), data, scratch, roots, n, tileRows, rowFloats);
        PipeBarrier<PIPE_ALL>();
        data = scratch;
    }
    if (row < t->rows) {
        const int validRows = t->rows - row < tileRows ? t->rows - row : tileRows;
        const int outStride = t->pass == 0 ? t->complexRowStride : outFloats;
        asc_copy_ub2gm_align(output + int64_t(outStride) * row, data, validRows, outFloats * 4, 0, outStride * 4,
                             rowFloats * 4);
    }
    PipeBarrier<PIPE_ALL>();
}
template <int J, int T>
__aicore__ inline void FinishWholeTile(__gm__ float* output, __ubuf__ float* returns, __ubuf__ float* x,
                                       __ubuf__ float* y, __ubuf__ float* roots, const __gm__ Tiling* t, int slot,
                                       int row, int prefix, int tileRows, int rowFloats, int outFloats)
{
    constexpr int fragment = 2 * J * T;
    auto* even = returns + 2 * slot * fragment;
    auto* origin = returns + 4 * fragment + 2 * slot * J;
    const int q = t->tail;
    CrossCoreWaitFlag<2, PIPE_V>(8 + slot);
    asc_vf_call<Restore<J, T, true>>(dim3(256), even, even + fragment, origin, x, 0, 0, prefix, q, tileRows, rowFloats);
    PipeBarrier<PIPE_ALL>();
    WriteTile(output, x, y, roots, t, row, tileRows, rowFloats, outFloats);
}
// The plan assigns a phase to every producer. Inactive partners participate
// in the same barriers but never write to the final output.
__aicore__ inline void StoreSplitColumns(__gm__ float* out, __ubuf__ float* data, int64_t offset, int q, int valid,
                                         int pitch, int lanes, int phases, int owner)
{
    for (int phase = 0; phase < phases; ++phase) {
        if (valid && phase == owner)
            asc_copy_ub2gm_align(out + 2 * offset, data, q, valid * 8, 0, pitch * 8, lanes * 8);
        if (phase + 1 < phases)
            SyncAll<true>();
    }
    PipeBarrier<PIPE_ALL>();
}
template <int J, int T, bool StageRows = false, bool Preplanned = false, bool PreTwisted = false, bool Ordered = false,
          bool VectorDc = false, bool GroupPipeline = false>
__aicore__ inline void Vector(__gm__ float* xg, __gm__ float* rg, __gm__ float* yg, const __gm__ Tiling* t,
                              const __gm__ AsdSip::OpParam::C2CFusedSchedule* schedule = nullptr, int splitPitch = 0,
                              int splitPhases = 1, int splitOwner = 0)
{
    constexpr int MH = 2 * J, fragment = MH * T;
    const int N = t->n, Q = t->tail, pass = t->pass;
    const bool packedReal = pass != 0 && N % 2 == 0, oddReal = pass != 0 && N % 2;
    const int fftSize = packedReal ? N / 2 : N, prefix = Preplanned ? schedule->prefix : fftSize / Q;
    const int tileRows = Preplanned ? schedule->tileRows :
                         StageRows  ? t->rowsPerAivTile :
                         pass == 0  ? 1 :
                                      t->rowsPerAivTile;
    const int groups = Preplanned ? schedule->groups : (tileRows * prefix + J - 1) / J;
    const int KB = t->kBlocks, NB = t->outBlocks, batch = t->rows, rowGroup = t->rowGroup;
    const int rootFloats = Preplanned ? schedule->rootFloats : (2 * N + 511) / 512 * 512;
    const int rowFloats = Preplanned ? schedule->stride : packedReal ? (N + 128 + 511) / 512 * 512 : rootFloats;
    const int resultBase = Preplanned ? schedule->resultBase : rootFloats + 2 * tileRows * rowFloats + 2 * fragment;
    const int spectrumFloats = 2 * (N / 2 + 1);
    const int inFloats = pass == 1 ? N : pass == 2 ? spectrumFloats : 2 * N;
    const int outFloats = pass == 1 ? spectrumFloats : pass == 2 ? N : 2 * N;
    const int inStride = pass == 0 ? t->complexRowStride : inFloats;
    const bool pipeline = pass != 0 && KB == 1 && NB == 1 && groups == 1 && t->realCubePipeline;
    __ubuf__ float arena[212 * 1024 / sizeof(float)];
    auto* roots = arena;
    auto* x = roots + rootFloats;
    auto* y = x + tileRows * rowFloats;
    const int packBase = rootFloats + 2 * tileRows * rowFloats;
    auto* packed = arena + packBase;
    // An equal base selects two shared pack/return slots. A separate pack
    // buffer is reused for every group and therefore has zero stride.
    const int packStep = GroupPipeline && !VectorDc && resultBase == packBase ? 2 * fragment : 0;
    int sub = GetSubBlockIdx();
    if constexpr (!PreTwisted) {
        asc_copy_gm2ub_align(roots, rg, 1, N * 8, 0, 0, false, 0, 0, 0);
        PipeBarrier<PIPE_ALL>();
    }
    int ordinal = 0, previousRow = 0;
    const int firstPair = Preplanned ? schedule->blocks[GetBlockIdx() / 2].start : 2 * (GetBlockIdx() / 2) * rowGroup;
    const int pairStep = Preplanned ? schedule->pairStep : 2 * GetBlockNum() * rowGroup;
    // Refill x while restoring into y. Finish waits for SendPacked before
    // reusing its two fragments for the two forward half-spectrum rows.
    const bool prefetch = J == 32 && T >= 32 && pipeline && packedReal && tileRows == 2 && prefix == 16 &&
                          N + 2 <= fragment;
    const bool fusePack = prefetch && N == 32 * Q && Q / 2 < T;
    const int pitch = prefetch && rowFloats > fragment ? fragment : rowFloats;
    for (int pair = firstPair; pair < batch; pair += pairStep) {
        for (int inner = 0; inner < rowGroup && pair + inner < batch; inner += tileRows) {
            // C2C aligned rows are independently owned; real passes retain their
            // alignment groups. A dummy partner still acknowledges every tile.
            int row = pair + sub * rowGroup + inner;
            if (prefetch) {
                if (!ordinal) {
                    LoadRealPair(x, xg, row, pair + inner, batch, inFloats, rowFloats);
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                for (int r = 0; r < tileRows; ++r) {
                    const int sourceRow = row + r < batch ? row + r : pair + inner;
                    asc_copy_gm2ub_align(x + r * rowFloats, xg + int64_t(inStride) * sourceRow, 1, inFloats * 4, 0, 0,
                                         false, 0, 0, 0);
                }
                PipeBarrier<PIPE_ALL>();
            }
            auto* source = x;
            auto* scratch = y;
            const bool unpack = prefetch && pass == 2 && t->inverse && N == 32 * Q;
            if (oddReal || (pass == 2 && !unpack)) {
                if (oddReal)
                    asc_vf_call<fft_mixed::OddRealBoundary<true>>(dim3(256), x, y, N, pass, tileRows, rowFloats);
                else
                    asc_vf_call<fft_mixed::BatchedRealBoundary<true>>(dim3(256), x, y, roots, N, tileRows, rowFloats);
                PipeBarrier<PIPE_ALL>();
                source = y;
                scratch = x;
            }
            // A fused inverse consumes the original half spectrum in the first V4.
            auto* transformed = source;
            if constexpr (!PreTwisted)
                transformed = CubePrefix<J, T>(source, scratch, roots, t, tileRows, rowFloats, 0, 0, unpack, fusePack);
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
                    FinishWholeTile<J, T>(yg, returns, prefetch ? y : x, prefetch ? packed : y, roots, t, 1 - slot,
                                          previousRow, prefix, tileRows, pitch, outFloats);
                else if (prefetch)
                    PipeBarrier<PIPE_ALL>();
                previousRow = row;
                ++ordinal;
                continue;
            }
            // Send the next prefix group to L1 before consuming the previous group.
            for (int i = 0; i <= groups; ++i) {
                if (i < groups) {
                    // Restore(i-2) has drained this slot. SendPacked finishes both
                    // copies before flag 2+slot lets Fixpipe write the same address.
                    auto* packet = packed + (i % 2) * packStep;
                    for (int k = 0; k < KB; ++k) {
                        asc_vf_call<Pack<J, T, false, PreTwisted>>(dim3(256), transformed, roots, packet, i, k, prefix,
                                                                   Q, tileRows, rowFloats, packedReal ? 2 : 1, packet);
                        PipeBarrier<PIPE_ALL>();
                        SendPacked(packet, fragment, i % 2, k, sub, KB);
                        if constexpr (VectorDc) {
                            asc_vf_call<ReduceDc<J, T>>(dim3(256), packet, transformed, result, i, k, prefix);
                            PipeBarrier<PIPE_ALL>();
                        }
                    }
                    CrossCoreSetFlag<2, PIPE_MTE3>(2 + i % 2);
                }
                if (i > 0)
                    for (int n = 0; n < NB; ++n) {
                        const int slot = GroupPipeline ? (i - 1) % 2 : n % 2;
                        CrossCoreWaitFlag<2, PIPE_V>(8 + slot);
                        auto* e = arena + resultBase + 2 * slot * fragment;
                        asc_vf_call<Restore<J, T>>(dim3(256), e, e + fragment, transformed, result, i - 1, n, prefix, Q,
                                                   tileRows, rowFloats);
                        PipeBarrier<PIPE_ALL>();
                        CrossCoreSetFlag<2, PIPE_V>(10 + slot);
                    }
            }
            if constexpr (PreTwisted) {
                if (splitPitch) {
                    // One logical tile holds Q rows of J complex values.
                    // Write the valid columns directly into [batch, Q, P].
                    const int perRow = (splitPitch + J - 1) / J;
                    const int group = row % perRow, first = group * J;
                    const int valid = splitPitch - first < J ? splitPitch - first : J;
                    const int64_t dst = int64_t(row / perRow) * Q * splitPitch + first;
                    StoreSplitColumns(yg, result, dst, Q, row < batch ? valid : 0, splitPitch, J, splitPhases,
                                      splitOwner);
                    continue;
                }
            }
            if constexpr (Ordered)
                fft_mixed::StoreOrderedRow(yg, result, row, N, batch);
            else
                WriteTile(yg, result, transformed, roots, t, row, tileRows, rowFloats, outFloats);
        }
    }
    if (ordinal)
        FinishWholeTile<J, T>(yg, arena + resultBase, x, y, roots, t, (ordinal - 1) % 2, previousRow, prefix, tileRows,
                              rowFloats, outFloats);
}
template <int J, int T, bool StageRows = false, bool Preplanned = false, bool C2CResidentWeights = false,
          bool Ordered = false, bool VectorDc = false, bool GroupPipeline = false, bool CacheWeights = false>
__aicore__ inline void Run(__gm__ float* x, __gm__ float* roots, __gm__ float* y, const __gm__ Tiling* t,
                           const __gm__ AsdSip::OpParam::C2CFusedSchedule* schedule = nullptr)
{
    if ASCEND_IS_AIC {
        Cube<J, T, StageRows, Preplanned, C2CResidentWeights, GroupPipeline, CacheWeights>(
            roots + (2 * t->n + 7) / 8 * 8, t, schedule);
    }
    if ASCEND_IS_AIV {
        Vector<J, T, StageRows, Preplanned, false, Ordered, VectorDc, GroupPipeline>(x, roots, y, t, schedule);
    }
}
} // namespace fft_cube_tiles
