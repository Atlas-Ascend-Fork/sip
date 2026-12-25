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

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

#include "fft_mixed_selection.h"
#include "params/fft_c2c_decompose.h"
#include "params/fft_c2c_split_plan.h"

namespace AsdSip::fft1d {
struct C2CResources {
    int aiv = 0, aic = 0;
};

// Test one parent row for each candidate. The group size subsequently
// bounds the product of the child length and its effective batch.
inline bool DirectC2C(int n, int rows)
{
    if (n < 1 || rows < 1)
        return false;
    if (n >= 32 && (n & (n - 1)) == 0) {
        // The optimized multirow entry handles 32/64 ahead of native dispatch.
        return n < 128 || fft::a5::Select(n, rows) != fft::a5::Route::Existing;
    }
    return CommonMixedEligible(n, rows, 0, false, true, true, true);
}

namespace c2c_detail {
// For repeated primes, extend just the products made with the previous copy.
inline std::vector<int> Divisors(const std::vector<int64_t>& primes)
{
    std::vector<int> divisors{1};
    size_t begin = 0;
    int64_t previous = 0;
    for (auto p : primes) {
        const size_t end = divisors.size();
        for (size_t i = p == previous ? begin : 0; i < end; ++i)
            divisors.push_back(static_cast<int>(divisors[i] * p));
        begin = end;
        previous = p;
    }
    return divisors;
}

inline bool DirectPair(int a, int b) { return DirectC2C(a, b) && DirectC2C(b, a); }

// Prefer a dedicated binary FFT, then aligned complex64 rows, then a larger
// minimum child batch. Fused small factors are handled before this search.
inline auto PairRank(int a, int b)
{
    const auto binary = [](int n) { return n >= 32 && (n & (n - 1)) == 0; };
    const int padded = (a % 4 != 0) + (b % 4 != 0);
    return std::make_tuple(binary(a) || binary(b), -padded, a);
}

// A fused outer radix saves two passes but reduces the inner FFT batch.
// For a long row with limited parallelism keep a balanced pair unless
// we can distribute at least eight independent jobs or split the row.
inline bool PreferSmallMerge(int inner, int factor, int rows, bool inverse, C2CResources cores)
{
    constexpr int minJobs = 8;
    const int count = factor * rows;
    if (factor == 2 || count >= 2 * minJobs)
        return true;
    if ((inner & (inner - 1)) == 0)
        return inner > 8192 || count >= minJobs;
    OpParam::FftMixedCommon child{inner, count, OpParam::MixedCommonPass::Complex, inverse, false, true};
    if (OpParam::SelectMixedCommonTile(child).buffers >= 3)
        return true;
    child.alignedComplexRows = true;
    const auto cube = OpParam::SelectCubeTail(child);
    if (!cube.tail)
        return count >= minJobs;
    // Whole-row Cube pairs two AIVs per AIC. A Cube tail alone does not
    // guarantee the extra parallelism of a split-row plan.
    if (inverse || cube.direct || cores.aiv <= 0 || cores.aic <= 0)
        return false;
    if (inner % 4)
        child.alignedComplexRows = !OpParam::C2CCompactRowsBalanced(child.rows, OpParam::C2CCompactRowGroup(inner),
                                                                    true, cores.aiv, cores.aic);
    row_split::Plan plan{};
    return row_split::CanSplitRows(plan, child, cube, cores.aiv, cores.aic);
}

inline int CompositeFactor(int n, const std::vector<int64_t>& primes, int batch, bool inverse, C2CResources cores)
{
    for (int factor : {2, 3, 4}) {
        if (n % factor || !DirectC2C(n / factor, factor))
            continue;
        const OpParam::FftC2CDecompose p{OpParam::DecomposePass::Transpose, n, factor, n / factor};
        if (PreferSmallMerge(p.inner, factor, p.GroupRows(batch), inverse, cores))
            return factor;
        break;
    }
    // A prime too large for a row cannot occur inside any direct child.
    // Isolate it once and plan the entire cofactor independently.
    const int largest = static_cast<int>(primes.back());
    if (!DirectC2C(largest, n / largest))
        return n / largest;

    const auto divisors = Divisors(primes);
    int best = 0;
    for (int a : divisors) {
        const int b = n / a;
        if (a < 2 || a > b || !DirectPair(a, b))
            continue;
        if (!best || PairRank(a, b) > PairRank(best, n / best))
            best = a;
    }
    if (best)
        return best;

    // One more level: minimize how many times the remaining decomposition
    // runs. Its two factors are also divisors of n. No child plans are built
    // during selection. A strictly smaller residual always permits recursion.
    for (int a : divisors) {
        if (a < 2 || (best && a >= best) || !DirectC2C(a, n / a))
            continue;
        const int rest = n / a;
        for (int b : divisors) {
            if (b >= 2 && b <= rest / b && rest % b == 0 && DirectPair(b, rest / b)) {
                best = a;
                break;
            }
        }
    }
    return best ? best : static_cast<int>(primes.front());
}
} // namespace c2c_detail

// primes is the ordered factorization of n. Internal power-of-two convolution
// lengths can reach 2^28, one bit beyond the public C2C length limit.
inline OpParam::FftC2CDecompose PlanC2CDecomposition(int n, const std::vector<int64_t>& primes, int batch = 1,
                                                     bool inverse = false, C2CResources cores = {})
{
    if (n < 2 || n > (1 << 28) || primes.empty() || batch < 1)
        return {};
    if (primes.size() == 1) {
        int length = 1;
        while (length < 2LL * n - 1)
            length *= 2;
        return {OpParam::DecomposePass::PadChirp, n, 0, length};
    }
    const int factor = (n & (n - 1)) == 0 ? 1 << (primes.size() / 2) :
                                            c2c_detail::CompositeFactor(n, primes, batch, inverse, cores);
    return {OpParam::DecomposePass::Transpose, n, factor, n / factor};
}

// Fuse only a top-level Bluestein child. Composite children keep their
// regular decomposition even when a deeper stage uses a chirp.
inline OpParam::FftC2CDecompose PlanRealChirp(int n, bool realInput, bool allowDirect = false)
{
    if (n < 3 || n > (1 << 27))
        return {};
    const int k = OpParam::RealFftSize(n);
    if ((!allowDirect && DirectC2C(k, 1)) || OpParam::LargestPrimeFactor(k) != k)
        return {};
    const auto child = PlanC2CDecomposition(k, {k});
    const auto first = realInput ? OpParam::DecomposePass::PackChirp : OpParam::DecomposePass::ExpandChirp;
    return {first, n, 0, child.inner};
}

enum class StripeAxis { RealRow, HalfSpectrumColumn, C2C };

inline bool PreferLongC2CChirp(int n, int largest, int length, int rows, int aiv)
{
    constexpr int minWork = 192;
    constexpr int waveWork = 208;
    const int64_t slots = (int64_t(rows) + aiv - 1) / aiv * aiv;
    const int64_t work = int64_t(n) * largest;
    const int64_t target = int64_t(length) * waveWork * rows;
    if (work * slots >= target)
        return true;
    if (rows > aiv || work < int64_t(length) * minWork)
        return false;

    // Within one AIV wave, estimate the last partial iteration of the
    // 256-thread paired-frequency loop in OddSymmetricStage. Each task
    // covers two frequencies and their mirrors. Ignore the separate DC loop.
    constexpr int threads = 256;
    const int pairs = (largest / 4) * (n / largest);
    const int paddedPairs = (pairs + threads - 1) / threads * threads;
    return int64_t(paddedPairs) * 4 * largest * slots >= target;
}

// A single large radix can dominate a composite transform. Bluestein
// works for the whole axis regardless of whether its length is prime.
inline OpParam::FftC2CDecompose PlanStripeChirp(int n, int rows, bool forward, int aiv, StripeAxis axis)
{
    if (n < 3 || n > 8192 || rows < 1 || aiv < 1)
        return {};
    const bool complexAxis = axis != StripeAxis::RealRow;
    const bool c2c = axis == StripeAxis::C2C;
    const int k = complexAxis ? n : OpParam::RealFftSize(n);
    const int stride = complexAxis ? 2 * n : 2 * (n / 2 + 1);
    if (rows > INT32_MAX / stride || k <= 251 || (!c2c && k < 512 && rows < 2LL * aiv))
        return {};
    const int largest = OpParam::LargestPrimeFactor(k);
    if (largest <= 251)
        return {};
    int length = 1;
    while (length < 2 * k - 1)
        length *= 2;
    // Beyond the single-UB kernels the two FFTs and three boundary stages
    // exchange full spectra through GM. Keep the real-transform threshold.
    if (length > 8192) {
        const bool useChirp = c2c ? PreferLongC2CChirp(k, largest, length, rows, aiv) :
                                    int64_t(k) * largest >= int64_t(length) * 256;
        if (!useChirp)
            return {};
    }
    const auto pass = complexAxis ? OpParam::DecomposePass::PadChirp :
                      forward     ? OpParam::DecomposePass::PackChirp :
                                    OpParam::DecomposePass::ExpandChirp;
    return {pass, n, 0, length};
}

} // namespace AsdSip::fft1d
