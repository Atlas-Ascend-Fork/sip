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
struct EvenSpectrumPair {
    float re, im, mirrorRe, mirrorIm;
};

// Match the scalar boundary's headroom for six terms. The intermediate
// sums can overflow even when both final frequencies are representable.
__simt_callee__ inline EvenSpectrumPair RestoreEvenPair(float ar, float ai, float br, float bi, float wr, float wi)
{
    constexpr float limit = __FLT_MAX__ / 8.0f;
    const bool large = ar > limit || ar < -limit || ai > limit || ai < -limit || br > limit || br < -limit ||
                       bi > limit || bi < -limit;
    const float scale = large ? 0.125f : 1.0f;
    const float factor = large ? 4.0f : 0.5f;
    const float xr = ar * scale, xi = ai * scale, yr = br * scale, yi = bi * scale;
    const float sr = xr + yr, si = xi - yi, dr = xr - yr, di = xi + yi;
    const float u = wr * di + wi * dr, v = wi * di - wr * dr;
    return {factor * (sr + u), factor * (si + v), factor * (sr - u), factor * (v - si)};
}

// X[k] and X[M-k] use the same packed FFT inputs and a single root.
__simt_vf__ __launch_bounds__(256) inline void PairedEvenOutput(__ubuf__ float* src, __ubuf__ float* dst,
                                                                __ubuf__ float* roots, int n, int rows, int stride)
{
    const int m = n / 2, count = (m + 1) / 2;
    for (int i = threadIdx.x; i < rows * count; i += 256) {
        const int base = i / count * stride, k = i % count;
        if (k == 0) {
            dst[base] = src[base] + src[base + 1];
            dst[base + 1] = 0.f;
            dst[base + n] = src[base] - src[base + 1];
            dst[base + n + 1] = 0.f;
            if (m % 2 == 0) {
                dst[base + m] = src[base + m];
                dst[base + m + 1] = -src[base + m + 1];
            }
            continue;
        }
        const int a = base + 2 * k, b = base + n - 2 * k;
        const auto pair = RestoreEvenPair(src[a], src[a + 1], src[b], src[b + 1], roots[2 * k], roots[2 * k + 1]);
        dst[a] = pair.re;
        dst[a + 1] = pair.im;
        dst[b] = pair.mirrorRe;
        dst[b + 1] = pair.mirrorIm;
    }
}

// Folded single-row R2C prefix. Adjacent frequencies of one real
// column share both input loads and their sum/difference.
__simt_vf__ __launch_bounds__(256) inline void ForwardRealPairs(__ubuf__ float* src, __ubuf__ float* dst,
                                                                __ubuf__ float* roots, int p, int q)
{
    const int cols = q / 2 + 1, pairs = (cols + 1) / 2, n = p * q;
    for (int i = threadIdx.x; i < p * pairs; i += 256) {
        const int b = i / pairs, u = 2 * (i % pairs), step = p * u;
        float re0 = src[b], re1 = re0, im0 = 0.f, im1 = 0.f;
        int w0 = 0, w1 = 0;
        for (int j = 1; j < cols; ++j) {
            w0 += step;
            w1 += step + p;
            if (w0 >= n)
                w0 -= n;
            if (w1 >= n)
                w1 -= n;
            const float a = src[b + j * p], c = src[b + n - j * p];
            const float sum = a + c, diff = a - c;
            re0 += sum * roots[2 * w0];
            im0 += diff * roots[2 * w0 + 1];
            re1 += sum * roots[2 * w1];
            im1 += diff * roots[2 * w1 + 1];
        }
        const int out = 2 * (b * cols + u), k = 2 * b * u;
        const float wr = roots[k], wi = roots[k + 1];
        dst[out] = re0 * wr - im0 * wi;
        dst[out + 1] = re0 * wi + im0 * wr;
        if (u + 1 < cols) {
            const float w = roots[k + 2 * b], v = roots[k + 2 * b + 1];
            dst[out + 2] = re1 * w - im1 * v;
            dst[out + 3] = re1 * v + im1 * w;
        }
    }
}

// N = P Q, both odd. Compute the Q-point real transforms first. Each
// b + j P column needs only H+1 frequencies. Fuse W_N^(b u) into the store.
__simt_vf__ __launch_bounds__(256) inline void ForwardRealFirst(__ubuf__ float* src, __ubuf__ float* dst,
                                                                __ubuf__ float* roots, int p, int q, int rows,
                                                                int stride)
{
    const int cols = q / 2 + 1, size = p * cols, n = p * q;
    for (int i = threadIdx.x; i < rows * size; i += 256) {
        const int base = i / size * stride, pos = i % size;
        const int b = pos / cols, u = pos % cols, step = p * u;
        const int x = base + b;
        float re = src[x], im = 0.f;
        int w = 0;
        for (int j = 1; j < cols; ++j) {
            w += step;
            if (w >= n)
                w -= n;
            const float a = src[x + j * p], c = src[x + n - j * p];
            re += (a + c) * roots[2 * w];
            im += (a - c) * roots[2 * w + 1];
        }
        const int cross = 2 * b * u;
        const float wr = roots[cross], wi = roots[cross + 1];
        dst[base + 2 * pos] = re * wr - im * wi;
        dst[base + 2 * pos + 1] = re * wi + im * wr;
    }
}

// Stockham stores each P transform contiguously. Slot u*P + v gives X[u + v Q].
// The missing columns follow from X[k] = conj(X[N-k]).
__simt_vf__ __launch_bounds__(256) inline void UnfoldRealOutput(__ubuf__ float* src, __ubuf__ float* dst, int n, int q,
                                                                int rows, int stride)
{
    const int p = n / q, count = n / 2 + 1;
    for (int i = threadIdx.x; i < rows * count; i += 256) {
        const int base = i / count * stride, k = i % count;
        const bool conjugate = k % q > q / 2;
        const int j = conjugate ? n - k : k;
        const int x = base + 2 * (j % q * p + j / q);
        dst[base + 2 * k] = src[x];
        dst[base + 2 * k + 1] = k == 0 ? 0.f : conjugate ? -src[x + 1] : src[x + 1];
    }
}
} // namespace fft_mixed
