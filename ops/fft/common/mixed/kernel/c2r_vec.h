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

namespace fft_mixed {
// Gather P rows of H+1 columns. Conjugate only when reading the unstored half.
__simt_vf__ __launch_bounds__(256) inline void GatherVecHalf(__ubuf__ float* half, __ubuf__ float* out, int n, int q,
                                                             int size, int rows, int stride)
{
    const int cols = q / 2 + 1;
    for (int i = threadIdx.x; i < rows * size; i += 256) {
        const int base = i / size * stride, pos = i % size;
        const int k = pos / cols * q + pos % cols;
        const int j = k <= n / 2 ? k : n - k;
        out[base + 2 * pos] = half[base + 2 * j];
        out[base + 2 * pos + 1] = k == 0 ? 0.f : k == j ? half[base + 2 * j + 1] : -half[base + 2 * j + 1];
    }
}

// After the crossing twiddle, Z[Q-h,u] = conj(Z[h,u]). Pack the real DC column
// and two planar columns per pair into the other UB buffer. No extra scratch.
__simt_vf__ __launch_bounds__(256) inline void TwistVecHalf(__ubuf__ float* src, __ubuf__ float* dst,
                                                            __ubuf__ float* roots, int p, int size, int rows,
                                                            int stride)
{
    for (int i = threadIdx.x; i < rows * size; i += 256) {
        const int base = i / size * stride, pos = i % size, h = pos / p, u = pos % p;
        const int k = base + 2 * pos;
        if (h == 0) {
            dst[base + u] = src[k];
            continue;
        }
        const int w = 2 * h * u;
        const float x = src[k], y = src[k + 1], wr = roots[w], wi = roots[w + 1];
        const int off = base + (2 * h - 1) * p + u;
        dst[off] = 2.f * (x * wr - y * wi);
        dst[off + p] = 2.f * (x * wi + y * wr);
    }
}

__simt_vf__ __launch_bounds__(256) inline void RealVecTail(__ubuf__ float* src, __ubuf__ float* dst,
                                                           __ubuf__ float* roots, int p, int q, int rows, int stride)
{
    const int size = p * (q / 2 + 1), n = p * q;
    for (int i = threadIdx.x; i < rows * size; i += 256) {
        const int v = (i % size) / p, base = i / size * stride + i % p;
        float c = src[base], s = 0.f;
        if (!v) {
            for (int h = 1; h <= q / 2; ++h)
                c += src[base + (2 * h - 1) * p];
            dst[base] = c;
            continue;
        }
        int w = 0;
        for (int h = 1; h <= q / 2; ++h) {
            w += v * p;
            if (w >= n)
                w -= n;
            c += src[base + (2 * h - 1) * p] * roots[2 * w];
            s += src[base + 2 * h * p] * roots[2 * w + 1];
        }
        dst[base + v * p] = c - s;
        dst[base + (q - v) * p] = c + s;
    }
}

template <int Q, int V, int H>
__simd_callee__ inline void AddRealPair(__ubuf__ float* src, uint32_t p, AscendC::Reg::RegTensor<uint32_t>& base,
                                        AscendC::Reg::MaskReg& mask, AscendC::Reg::RegTensor<float>& c,
                                        AscendC::Reg::RegTensor<float>& s)
{
    using namespace AscendC;
    constexpr int k = V * H % Q, j = k <= Q / 2 ? k : Q - k;
    constexpr float wr = Q == 3 ? -0.5f :
                         Q == 5 ? (j == 1 ? 0.3090169944f : -0.8090169944f) :
                         j == 1 ? 0.6234898019f :
                         j == 2 ? -0.2225209340f :
                                  -0.9009688679f;
    constexpr float absWi = Q == 3 ? 0.8660254038f :
                            Q == 5 ? (j == 1 ? 0.9510565163f : 0.5877852523f) :
                            j == 1 ? 0.7818314825f :
                            j == 2 ? 0.9749279122f :
                                     0.4338837391f;
    constexpr float wi = k <= Q / 2 ? absWi : -absWi;
    Reg::RegTensor<uint32_t> idx;
    Reg::RegTensor<float> x, tmp;
    Reg::Adds(idx, base, (2U * H - 1U) * p, mask);
    Reg::Gather(x, src, idx, mask);
    Reg::Muls(tmp, x, wr, mask);
    Reg::Add(c, c, tmp, mask);
    Reg::Adds(idx, base, 2U * H * p, mask);
    Reg::Gather(x, src, idx, mask);
    Reg::Muls(tmp, x, wi, mask);
    Reg::Add(s, s, tmp, mask);
}

template <int Q, int V>
__simd_callee__ inline void EmitRealPair(__ubuf__ float* src, __ubuf__ float* dst, uint32_t p,
                                         AscendC::Reg::RegTensor<uint32_t>& base, AscendC::Reg::MaskReg& mask)
{
    using namespace AscendC;
    Reg::RegTensor<float> c, s, value;
    Reg::RegTensor<uint32_t> idx;
    Reg::Gather(c, src, base, mask);
    Reg::Duplicate(s, 0.f, mask);
    AddRealPair<Q, V, 1>(src, p, base, mask, c, s);
    if constexpr (Q >= 5)
        AddRealPair<Q, V, 2>(src, p, base, mask, c, s);
    if constexpr (Q == 7)
        AddRealPair<Q, V, 3>(src, p, base, mask, c, s);
    Reg::Adds(idx, base, V * p, mask);
    Reg::Sub(value, c, s, mask);
    Reg::Scatter(dst, value, idx, mask);
    Reg::Adds(idx, base, (Q - V) * p, mask);
    Reg::Add(value, c, s, mask);
    Reg::Scatter(dst, value, idx, mask);
}

template <int Q>
__no_simd_vf_fusion__ __simd_vf__ inline void SmallRealVecTail(__ubuf__ float* src, __ubuf__ float* dst, uint32_t p,
                                                               uint32_t rows, uint32_t stride)
{
    using namespace AscendC;
    const uint32_t cols = rows >= 4 ? 16U : rows >= 2 ? 32U : 64U;
    for (uint32_t row = 0; row < rows; row += 64U / cols) {
        for (uint32_t first = 0; first < p; first += cols) {
            Reg::MaskReg mask;
            Reg::RegTensor<uint32_t> u, off, base, idx;
            Reg::RegTensor<float> dc, x;
            TileIndices(u, off, mask, first, p, row, rows, stride, cols);
            Reg::Add(base, u, off, mask);
            Reg::Gather(dc, src, base, mask);
            for (uint32_t h = 1; h <= Q / 2; ++h) {
                Reg::Adds(idx, base, (2U * h - 1U) * p, mask);
                Reg::Gather(x, src, idx, mask);
                Reg::Add(dc, dc, x, mask);
            }
            Reg::Scatter(dst, dc, base, mask);
            EmitRealPair<Q, 1>(src, dst, p, base, mask);
            if constexpr (Q >= 5)
                EmitRealPair<Q, 2>(src, dst, p, base, mask);
            if constexpr (Q == 7)
                EmitRealPair<Q, 3>(src, dst, p, base, mask);
        }
    }
}

// Each pair shares a root and the two input values. The self-paired middle
// frequency and the DC/Nyquist pack each have exactly one writer.
__simt_vf__ __launch_bounds__(256) inline void PairedEvenInput(__ubuf__ float* src, __ubuf__ float* dst,
                                                               __ubuf__ float* roots, int n, int rows, int stride)
{
    const int m = n / 2;
    for (int row = threadIdx.x; row < rows; row += 256) {
        const int off = row * stride;
        dst[off] = src[off] + src[off + n];
        dst[off + 1] = src[off] - src[off + n];
    }
    for (int i = threadIdx.x; i < rows * (m / 2); i += 256) {
        const int base = i / (m / 2) * stride;
        const int k = i % (m / 2) + 1;
        const int a = base + 2 * k, b = base + 2 * (m - k);
        if (a == b) {
            dst[a] = 2.f * src[a];
            dst[a + 1] = -2.f * src[a + 1];
            continue;
        }
        const float dr = src[a] - src[b], di = src[a + 1] + src[b + 1];
        const float sr = src[a] + src[b], si = src[a + 1] - src[b + 1];
        const float wr = roots[2 * k], wi = roots[2 * k + 1];
        const float u = wr * di + wi * dr, v = wr * dr - wi * di;
        dst[a] = sr - u;
        dst[a + 1] = si + v;
        dst[b] = sr + u;
        dst[b + 1] = v - si;
    }
}
} // namespace fft_mixed
