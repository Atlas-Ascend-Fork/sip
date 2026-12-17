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
template <bool TwoFrequencies, bool Planar = false, bool SkipFirstTwiddle = false, int FixedRadix = 0,
          bool FirstStage = false>
__simt_vf__ __launch_bounds__(256) inline void BatchedOddStage(__ubuf__ float* allSrc, __ubuf__ float* allDst,
                                                               __ubuf__ float* roots, int size, int rootN,
                                                               int dynamicRadix, int stagePrev, int rows, int rowStride)
{
    const int prev = FirstStage ? 1 : stagePrev;
    const int radix = FixedRadix > 0 ? FixedRadix : dynamicRadix;
    const int half = radix / 2;
    const int part = size / radix;
    // Final Stockham stage spans a single group. No quotient or remainder is needed.
    const bool last = SkipFirstTwiddle && prev == part;
    const int outerStep = rootN / (prev * radix);
    const int innerStep = rootN / radix;
    // Planar mode writes rotated sums/differences into the other row buffer.
    // It then returns the interleaved FFT result in src. This uses the same
    // two row buffers and protects all source reads with the existing barrier.

    const int componentStride = Planar ? size : 1;
    const int elementStride = Planar ? 1 : 2;
    const int pairWork = (half + (Planar ? 1 : 0)) * part;
    for (int globalWork = threadIdx.x; globalWork < rows * (pairWork); globalWork += 256) {
        const int row = globalWork / (pairWork), work = globalWork % (pairWork);
        auto* src = allSrc + row * rowStride;
        auto* dst = allDst + row * rowStride;
        auto* values = Planar ? dst : src;
        auto* result = Planar ? src : dst;
        const int p = (Planar ? 0 : 1) + work / part;
        const int mirror = radix - p;
        const int butterfly = work % part;
        if constexpr (Planar) {
            if (p == 0) {
                values[butterfly] = src[2 * butterfly];
                values[size + butterfly] = src[2 * butterfly + 1];
                continue;
            }
        }
        const int a = 2 * (butterfly + p * part);
        const int b = 2 * (butterfly + mirror * part);
        float ar, ai, br, bi;
        if (SkipFirstTwiddle && prev == 1) {
            ar = src[a];
            ai = src[a + 1];
            br = src[b];
            bi = src[b + 1];
        } else {
            const int twist = (last ? butterfly : butterfly % prev) * outerStep;
            const int wa = 2 * p * twist;
            const int wb = 2 * mirror * twist;
            ar = src[a] * roots[wa] - src[a + 1] * roots[wa + 1];
            ai = src[a] * roots[wa + 1] + src[a + 1] * roots[wa];
            br = src[b] * roots[wb] - src[b + 1] * roots[wb + 1];
            bi = src[b] * roots[wb + 1] + src[b + 1] * roots[wb];
        }
        const int sum = elementStride * (butterfly + p * part);
        const int diff = elementStride * (butterfly + mirror * part);
        values[sum] = ar + br;
        values[sum + componentStride] = ai + bi;
        values[diff] = ar - br;
        values[diff + componentStride] = ai - bi;
    }
    asc_syncthreads();

    // In the tiled variant leave DC and any unpaired last frequency here.
    const int singles = TwoFrequencies ? 1 + (half % 2) : half + 1;
    for (int globalWork = threadIdx.x; globalWork < rows * (singles * part); globalWork += 256) {
        const int row = globalWork / (singles * part), work = globalWork % (singles * part);
        auto* src = allSrc + row * rowStride;
        auto* dst = allDst + row * rowStride;
        auto* values = Planar ? dst : src;
        auto* result = Planar ? src : dst;
        const int q = TwoFrequencies ? (work / part) * half : work / part;
        const int butterfly = work % part;
        const int output = last ? butterfly : (butterfly / prev) * (prev * radix) + butterfly % prev;
        float evenRe = values[elementStride * butterfly];
        float evenIm = values[elementStride * butterfly + componentStride];
        if (q == 0) {
            for (int p = 1; p <= half; ++p) {
                const int a = elementStride * (butterfly + p * part);
                evenRe += values[a];
                evenIm += values[a + componentStride];
            }
            result[2 * output] = evenRe;
            result[2 * output + 1] = evenIm;
            continue;
        }
        float oddRe = 0.0f;
        float oddIm = 0.0f;
        const int stride = q * innerStep;
        int w = 0;
        for (int p = 1; p <= half; ++p) {
            w += stride;
            if (w >= rootN)
                w -= rootN;
            // The plan's roots already contain the sign of this transform.
            const float cosine = roots[2 * w];
            const float sine = roots[2 * w + 1];
            const int a = elementStride * (butterfly + p * part);
            const int b = elementStride * (butterfly + (radix - p) * part);
            evenRe += cosine * values[a];
            evenIm += cosine * values[a + componentStride];
            oddRe += sine * values[b];
            oddIm += sine * values[b + componentStride];
        }
        const int first = 2 * (output + q * prev);
        const int second = 2 * (output + (radix - q) * prev);
        result[first] = evenRe - oddIm;
        result[first + 1] = evenIm + oddRe;
        result[second] = evenRe + oddIm;
        result[second + 1] = evenIm - oddRe;
    }
    if constexpr (TwoFrequencies) {
        for (int globalWork = threadIdx.x; globalWork < rows * ((half / 2) * part); globalWork += 256) {
            const int row = globalWork / ((half / 2) * part), work = globalWork % ((half / 2) * part);
            auto* src = allSrc + row * rowStride;
            auto* dst = allDst + row * rowStride;
            auto* values = Planar ? dst : src;
            auto* result = Planar ? src : dst;
            const int q = 1 + 2 * (work / part);
            const int butterfly = work % part;
            const int output = last ? butterfly : (butterfly / prev) * (prev * radix) + butterfly % prev;
            const float dcRe = values[elementStride * butterfly];
            const float dcIm = values[elementStride * butterfly + componentStride];
            float evenRe[2] = {dcRe, dcRe}, evenIm[2] = {dcIm, dcIm};
            float oddRe[2] = {}, oddIm[2] = {};
            int index[2] = {};
            for (int p = 1; p <= half; ++p) {
                const int a = elementStride * (butterfly + p * part);
                const int b = elementStride * (butterfly + (radix - p) * part);
                const float sumRe = values[a], sumIm = values[a + componentStride];
                const float diffRe = values[b], diffIm = values[b + componentStride];
#pragma unroll
                for (int lane = 0; lane < 2; ++lane) {
                    index[lane] += (q + lane) * innerStep;
                    if (index[lane] >= rootN)
                        index[lane] -= rootN;
                    const float c = roots[2 * index[lane]];
                    const float s = roots[2 * index[lane] + 1];
                    evenRe[lane] += c * sumRe;
                    evenIm[lane] += c * sumIm;
                    oddRe[lane] += s * diffRe;
                    oddIm[lane] += s * diffIm;
                }
            }
#pragma unroll
            for (int lane = 0; lane < 2; ++lane) {
                const int first = 2 * (output + (q + lane) * prev);
                const int second = 2 * (output + (radix - q - lane) * prev);
                result[first] = evenRe[lane] - oddIm[lane];
                result[first + 1] = evenIm[lane] + oddRe[lane];
                result[second] = evenRe[lane] + oddIm[lane];
                result[second + 1] = evenIm[lane] - oddRe[lane];
            }
        }
    }
}
template <bool inverse>
__simt_vf__ __launch_bounds__(256) inline void BatchedRealBoundary(__ubuf__ float* allSrc, __ubuf__ float* allDst,
                                                                   __ubuf__ float* roots, int n, int rows,
                                                                   int rowStride)
{
    const int m = n / 2;
    if (inverse) {
        for (int row = threadIdx.x; row < rows; row += 256) {
            auto* src = allSrc + row * rowStride;
            auto* dst = allDst + row * rowStride;
            dst[0] = src[0] + src[n];
            dst[1] = src[0] - src[n];
        }
    }
    const int count = inverse ? m - 1 : m + 1;
    for (int work = threadIdx.x; work < rows * count; work += 256) {
        const int row = work / count, k = work % count + (inverse ? 1 : 0);
        auto* src = allSrc + row * rowStride;
        auto* dst = allDst + row * rowStride;
        const int a = inverse ? k : k % m, b = inverse ? m - k : (m - k) % m;
        const float ar = src[2 * a], ai = src[2 * a + 1], br = src[2 * b], bi = src[2 * b + 1];
        const float wr = roots[2 * k], wi = roots[2 * k + 1];
        if (inverse) {
            // Twice the packed inverse spectrum: an unnormalized M inverse
            // then yields the public unnormalized N real inverse. Large spectra
            // can overflow the raw ar + br sum while the cancelled result stays
            // finite; mirror the forward branch guard and restore the scale.
            constexpr float limit = __FLT_MAX__ / 8.0f;
            const bool large = ar > limit || ar < -limit || ai > limit || ai < -limit || br > limit || br < -limit ||
                               bi > limit || bi < -limit;
            const float scale = large ? 0.125f : 1.0f;
            const float factor = large ? 8.0f : 1.0f;
            const float xr = ar * scale, xi = ai * scale, yr = br * scale, yi = bi * scale;
            const float dr = xr - yr, di = xi + yi;
            dst[2 * k] = factor * (xr + yr - wr * di - wi * dr);
            dst[2 * k + 1] = factor * (xi - yi + wr * dr - wi * di);
        } else {
            // Each unscaled component can add three pairs of packed values. Leave
            // headroom for all six terms, then restore the scale after cancellation.
            constexpr float limit = __FLT_MAX__ / 8.0f;
            const bool large = ar > limit || ar < -limit || ai > limit || ai < -limit || br > limit || br < -limit ||
                               bi > limit || bi < -limit;
            const float scale = large ? 0.125f : 1.0f;
            const float factor = large ? 4.0f : 0.5f;
            const float xr = ar * scale, xi = ai * scale, yr = br * scale, yi = bi * scale;
            const float dr = xr - yr, di = xi + yi;
            dst[2 * k] = factor * (xr + yr + wr * di + wi * dr);
            dst[2 * k + 1] = factor * (xi - yi - wr * dr + wi * di);
            if (k == 0 || k == m)
                dst[2 * k + 1] = 0;
        }
    }
}

// Odd-length real rows use the same N-point butterflies as C2C. The last stored
// frequency has a distinct conjugate partner; only DC is self-conjugate.
template <bool Input>
__simt_vf__ __launch_bounds__(256) inline void OddRealBoundary(__ubuf__ float* src, __ubuf__ float* dst, int n,
                                                               int pass, int rows, int stride)
{
    if constexpr (!Input) {
        if (pass == 1) {
            for (int row = threadIdx.x; row < rows; row += 256)
                src[row * stride + 1] = 0;
            return;
        }
    }
    for (int work = threadIdx.x; work < rows * n; work += 256) {
        const int k = work % n, base = work / n * stride;
        if constexpr (Input) {
            if (pass == 1) {
                dst[base + 2 * k] = src[base + k];
                dst[base + 2 * k + 1] = 0;
            } else {
                const int j = k <= n / 2 ? k : n - k;
                dst[base + 2 * k] = src[base + 2 * j];
                dst[base + 2 * k + 1] = k == 0 ? 0 : k == j ? src[base + 2 * j + 1] : -src[base + 2 * j + 1];
            }
        } else {
            dst[base + k] = src[base + 2 * k];
        }
    }
}
} // namespace fft_mixed
