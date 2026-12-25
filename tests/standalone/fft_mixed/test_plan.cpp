/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <cmath>
#include "fft2d_batch.h"
#include "fft_c2c_factor_plan.h"
#include "fft_mixed_selection.h"
#include "utils/include/utils/fft_common_func.h"
#include "params/fft_c2c_decompose.h"
#include "params/fft_c2r_split_plan.h"
#include "params/fft_r2c_split_plan.h"
using namespace AsdSip;
void require(bool b)
{
    if (!b)
        throw std::runtime_error("host contract failed");
}

static int RealTileBytes(const OpParam::FftMixedCommon& p, const OpParam::CubeTailPlan& c, bool pipeline)
{
    const int n = static_cast<int>(p.n);
    const int rootFloats = (2 * n + 511) / 512 * 512;
    const int rowFloats = n % 2 ? rootFloats : (n + 128 + 511) / 512 * 512;
    // One packed input and one return per slot. Non-pipelined C2R with one output block writes slot 0 only.
    const int returns = p.pass == OpParam::MixedCommonPass::Hermitian && !pipeline && c.outBlocks == 1 ? 1 : 2;
    return 4 * (rootFloats + 2 * c.rowsPerAivTile * rowFloats) + 16 * (1 + returns) * c.lanes * c.width +
           (pipeline ? 16 * c.lanes : 0);
}

static auto PlanSplit(int n) { return fft1d::PlanC2CDecomposition(n, orderedFactorize(n)); }

static bool FitsInOneSplit(int n, int rows)
{
    if (fft1d::DirectC2C(n, rows))
        return true;
    const auto s = PlanSplit(n);
    return s.Valid() && s.factor && fft1d::DirectC2C(s.factor, s.inner) && fft1d::DirectC2C(s.inner, s.factor);
}

static void CheckAllLongC2CLengths()
{
    constexpr int first = 9001, last = 1 << 27;
    constexpr int lengthCount = last - first + 1;
    // Every composite in the interval has a smallest prime factor <= sqrt(last).
    // Zero entries after sieving are primes. Only this optional host check stores the table.
    std::vector<uint16_t> smallest(last + 1);
    for (int p = 2; p * p <= last; ++p) {
        if (smallest[p])
            continue;
        for (int m = p * p; m <= last; m += p) {
            if (!smallest[m])
                smallest[m] = static_cast<uint16_t>(p);
        }
    }
    int primes = 0, binary = 0, one = 0, two = 0;
    std::vector<int64_t> factors;
    for (int n = first; n <= last; ++n) {
        factors.clear();
        int left = n;
        while (smallest[left]) {
            factors.push_back(smallest[left]);
            left /= smallest[left];
        }
        factors.push_back(left);
        const int p = static_cast<int>(factors.front());
        const auto shape = fft1d::PlanC2CDecomposition(n, factors, 1, false, {64, 32});
        bool ok = shape.Valid() && shape.n == n;
        if (p == n) {
            ++primes;
            ok = ok && shape.pass == OpParam::DecomposePass::PadChirp && shape.inner / 2 < 2LL * n - 1;
        } else {
            ok = ok && shape.pass == OpParam::DecomposePass::Transpose && shape.factor < n && shape.inner < n;
            if ((n & (n - 1)) == 0) {
                ++binary;
                ok = ok && shape.factor <= shape.inner && shape.inner <= 2 * shape.factor;
            }
            if (left <= 19 && !fft1d::DirectC2C(n, 1)) {
                if (fft1d::DirectC2C(shape.factor, shape.inner) && fft1d::DirectC2C(shape.inner, shape.factor)) {
                    ++one;
                } else {
                    ++two;
                    ok = ok && FitsInOneSplit(shape.factor, shape.inner) && FitsInOneSplit(shape.inner, shape.factor);
                }
            }
        }
        if (!ok)
            throw std::runtime_error("invalid long C2C decomposition for N=" + std::to_string(n));
    }
    // A prime can expand to a length larger than itself. Verify every possible
    // convolution size terminates at native binary FFTs, including 2^28.
    for (int length = 1 << 15; length <= (1 << 28); length *= 2) {
        if (fft::a5::Select(length, 1) != fft::a5::Route::Existing)
            continue;
        const auto shape = PlanSplit(length);
        require(shape.Valid() && fft::a5::Select(shape.inner, shape.factor) != fft::a5::Route::Existing &&
                fft::a5::Select(shape.factor, shape.inner) != fft::a5::Route::Existing);
    }
    require(primes == 7602436 && binary == 14);
    require(one == 38086 && two == 7861);
    std::cout << "FORMER_ARCH35 one_split=" << one << " two_splits=" << two << '\n';
    std::cout << "LONG_C2C_HOST_PASS lengths=" << lengthCount << " primes=" << primes
              << " composites=" << (lengthCount - primes) << " powers_of_two=" << binary << '\n';
}

static void CheckAllLongRealLengths()
{
    constexpr int first = 8193, last = 1 << 27;
    constexpr int lengthCount = last - first + 1;
    int regBase = 0;
    for (int n = first; n <= last; ++n) {
        const int h = n / 2 + 1, k = n % 2 ? n : n / 2;
        const auto forward = OpParam::PlanRealDecomposition(n, true);
        const auto inverse = OpParam::PlanRealDecomposition(n, false);
        const bool binary = n == 16384 || n == 32768 || n == 65536 || n == 131072;
        regBase += binary;
        const bool ok = fft::a5::UseRealDecomposition(n, 1, false) == !binary &&
                        fft::a5::UseRealDecomposition(n, 256, false) == !binary &&
                        (k > 9000 || fft1d::DirectC2C(k, 1)) && fft::a5::UseRealDecomposition(n, 1, true) &&
                        forward.prepare.Valid() && forward.finish.Valid() && inverse.prepare.Valid() &&
                        inverse.finish.Valid() && forward.prepare.RealInput() && inverse.finish.RealOutput() &&
                        forward.prepare.InputLength() == n && forward.prepare.OutputLength() == k &&
                        forward.finish.InputLength() == k && forward.finish.OutputLength() == h &&
                        inverse.prepare.InputLength() == h && inverse.prepare.OutputLength() == k &&
                        inverse.finish.InputLength() == k && inverse.finish.OutputLength() == n &&
                        forward.finish.CoefficientLength() == (n % 2 ? 1 : k) &&
                        inverse.prepare.CoefficientLength() == forward.finish.CoefficientLength();
        if (!ok)
            throw std::runtime_error("invalid long real transform for N=" + std::to_string(n));
    }
    require(!OpParam::PlanRealDecomposition(last + 1, false).prepare.Valid());
    std::cout << "LONG_REAL_HOST_PASS first=" << first << " last=" << last << " lengths=" << lengthCount
              << " regbase_per_direction=" << regBase << " decomposed_per_direction=" << (lengthCount - regBase)
              << '\n';
}

static void CheckHermitianSplits()
{
    using namespace AsdSip::OpParam;
    constexpr int aiv = 64, aic = 32;
    for (const int n : {7175, 7921, 8113}) {
        FftMixedCommon p{n, 16, MixedCommonPass::Hermitian, true, false, true};
        c2r_split::PlanHermitianTail(p, aiv, aic);
        const auto cube = SelectCubeTail(p);
        std::vector<float> tw(MixedCommonCoeffFloats(p));
        c2r_split::Plan split{};
        c2r_split::ScheduleHermitian(split, p, cube, aiv, aic, tw);
        require(split.shards > 1 && split.prefixBlocks > 0 && split.prefixBlocks <= aiv);
        require(split.p * split.q == n && split.cubeBlocks <= aic);
        require(C2CAlignedRowFloats(n) + C2CAlignedRowFloats(split.prefix.n) + 2 * split.arenaStride <=
                MIXED_ARENA_FLOATS);
        if (n == 7175) {
            require(!cube.tail && !split.width && c2r_split::PlanVecTail(split).foldOdd);
            require(c2r_split::SplitWorkspaceFloats(split) == split.workspaceFloats);
        } else {
            require(cube.tail == split.q && split.cubeBlocks > 0);
            require(split.cube.complexRowStride == 2 * c2r_split::LANES * (split.q / 2 + 1));
            require(c2r_split::SplitWorkspaceFloats(split) ==
                    split.workspaceFloats + int64_t(split.cube.rows) * split.cube.n);
        }
    }
    require(c2r_split::CanPhaseHermitianRows(8113, 256, aiv, aic));
    require(!c2r_split::CanPhaseHermitianRows(8113, 65, aiv, aic));
}

static void CheckForwardSplits()
{
    using namespace AsdSip::OpParam;
    constexpr int aiv = 64, aic = 32;
    for (const int batch : {1, 16, 256}) {
        FftMixedCommon p{8113, batch, MixedCommonPass::Real, false, false, true};
        const auto cube = SelectCubeTail(p);
        r2c_split::Plan split{};
        const int radix = r2c_split::PrepareForward(split, p, cube, aiv, aic);
        if (batch == 256) {
            require(!radix && !split.shards);
            continue;
        }
        require(radix > 0 && split.p * split.q == p.n && split.q == cube.tail);
        require(split.prefixBlocks == batch * split.shards && split.prefixBlocks <= aiv);
        require(split.cubeBlocks > 0 && split.cubeBlocks <= aic);
        require(split.cubeWeights + 2 * split.arenaStride <= MIXED_ARENA_FLOATS);
        require(split.workspaceFloats == int64_t(split.cube.rows) * split.cube.complexRowStride);
        require(split.cube.n == (batch == 1 ? 8 : 24) * split.q);
        require(r2c_split::FuseForwardOutput(split) == (batch == 1));
        std::vector<float> tw(MixedCommonCoeffFloats(p));
        r2c_split::PackForwardRoots(split, radix, tw);
    }
    FftMixedCommon even{5618, 16, MixedCommonPass::Real, false, false, true};
    r2c_split::Plan split{};
    require(r2c_split::PrepareForward(split, even, SelectCubeTail(even), aiv, aic) == 1);
    require(2 * split.p * split.q == even.n && split.cube.n == 16 * split.q);
    require(!r2c_split::FuseForwardOutput(split) && split.outputBlocks > 0);
}

static void CheckC2CStripeChirp()
{
    using fft1d::PlanStripeChirp;
    using fft1d::StripeAxis;
    for (bool forward : {true, false}) {
        for (int n : {251, 4096, 8192, 8209})
            require(!PlanStripeChirp(n, 1, forward, 64, StripeAxis::C2C).Valid());
        const auto small = PlanStripeChirp(257, 47, forward, 64, StripeAxis::C2C);
        require(small.Valid() && small.pass == OpParam::DecomposePass::PadChirp && small.inner == 1024);
        require(!PlanStripeChirp(257, 47, forward, 64, StripeAxis::HalfSpectrumColumn).Valid());
        // A nearly full wave and a second wave with only one row have different costs.
        for (int aiv : {32, 64, 72}) {
            require(PlanStripeChirp(4369, aiv / 4, forward, aiv, StripeAxis::C2C).Valid());
            require(!PlanStripeChirp(4369, aiv / 2, forward, aiv, StripeAxis::C2C).Valid());
            require(!PlanStripeChirp(7940, aiv - 1, forward, aiv, StripeAxis::C2C).Valid());
            require(!PlanStripeChirp(7940, aiv, forward, aiv, StripeAxis::C2C).Valid());
            require(PlanStripeChirp(7940, aiv + 1, forward, aiv, StripeAxis::C2C).Valid());
            require(PlanStripeChirp(8189, aiv, forward, aiv, StripeAxis::C2C).Valid());
            // Both 4314 and 7327 would qualify after padding, but only 7327 reaches 192.
            require(!PlanStripeChirp(4314, aiv, forward, aiv, StripeAxis::C2C).Valid());
            require(PlanStripeChirp(7327, aiv, forward, aiv, StripeAxis::C2C).Valid());
            require(!PlanStripeChirp(7327, 2 * aiv, forward, aiv, StripeAxis::C2C).Valid());
            require(!PlanStripeChirp(7184, aiv, forward, aiv, StripeAxis::C2C).Valid());
            require(!PlanStripeChirp(7327, aiv, forward, aiv, StripeAxis::HalfSpectrumColumn).Valid());
            require(!PlanStripeChirp(7940, aiv - 1, forward, aiv, StripeAxis::HalfSpectrumColumn).Valid());
            require(!PlanStripeChirp(7940, aiv + 1, forward, aiv, StripeAxis::HalfSpectrumColumn).Valid());
        }
        const int limit = INT32_MAX / (2 * 8191);
        require(PlanStripeChirp(8191, limit, forward, 64, StripeAxis::C2C).Valid());
        require(!PlanStripeChirp(8191, limit + 1, forward, 64, StripeAxis::C2C).Valid());
    }
}

static void CheckRealGroups()
{
    using fft1d::StripeAxis;
    for (bool realInput : {true, false}) {
        for (int n : {1543, 3086}) {
            require(!fft1d::PlanRealChirp(n, realInput).Valid());
            auto plan = fft1d::PlanStripeChirp(n, 4272, realInput, 64, StripeAxis::RealRow);
            require(plan.Valid() && plan.RealInput() == realInput && plan.ChirpLength() == 1543);
            require(plan.inner == 4096 && plan.GroupRows(4272) == 252);
        }
        for (int n : {251, 502, 1536, 1545, 8192, 8209})
            require(!fft1d::PlanStripeChirp(n, 1024, realInput, 64, StripeAxis::RealRow).Valid());
        require(!fft1d::PlanStripeChirp(257, 127, realInput, 64, StripeAxis::RealRow).Valid());
        require(fft1d::PlanStripeChirp(257, 128, realInput, 64, StripeAxis::RealRow).Valid());
        require(fft1d::PlanStripeChirp(521, 32, realInput, 64, StripeAxis::RealRow).Valid());
        // Test both axis types across the public 2D grid, including the
        // last safe batch and the next batch for interleaved float indexing.
        for (int n = 2; n <= 8192; ++n) {
            for (bool complexAxis : {false, true}) {
                const int k = complexAxis || n % 2 ? n : n / 2;
                const int stride = complexAxis ? 2 * n : 2 * (n / 2 + 1);
                const int limit = INT32_MAX / stride;
                const auto axis = complexAxis ? StripeAxis::HalfSpectrumColumn : StripeAxis::RealRow;
                auto p = fft1d::PlanStripeChirp(n, limit, realInput, 64, axis);
                require(!fft1d::PlanStripeChirp(n, limit + 1, realInput, 64, axis).Valid());
                if (!p.Valid())
                    continue;
                require(p.RealChirp() != complexAxis && p.ChirpLength() == k);
                require(p.inner >= 2 * k - 1 && p.inner / 2 < 2 * k - 1);
                require(complexAxis ? p.pass == OpParam::DecomposePass::PadChirp : p.RealInput() == realInput);
            }
        }
        require(fft1d::PlanStripeChirp(2 * 3 * 271, 128, realInput, 64, StripeAxis::RealRow).Valid());
        require(fft1d::PlanStripeChirp(2 * 337, 128, realInput, 64, StripeAxis::HalfSpectrumColumn).Valid());
        require(!fft1d::PlanStripeChirp(16 * 283, 128, realInput, 64, StripeAxis::HalfSpectrumColumn).Valid());
        require(fft1d::PlanStripeChirp(3 * 2053, 128, realInput, 64, StripeAxis::RealRow).Valid());
        for (int n : {1, 2, 8193, 9009, 10000, 18048, 36004, 519232, 1 << 27})
            require(!fft1d::PlanRealChirp(n, realInput).Valid());
        for (int n : {9001, 18002, 65537, 524309, 134217689}) {
            const int bins = n % 2 ? n : n / 2;
            auto pack = fft1d::PlanRealChirp(n, realInput);
            require(pack.Valid() && pack.ChirpLength() == bins && pack.inner == PlanSplit(bins).inner);
            const int rows = pack.GroupRows(33);
            pack.rows = rows;
            auto finish = pack;
            finish.pass = realInput ? OpParam::DecomposePass::EmitChirp : OpParam::DecomposePass::UnpackChirp;
            require(pack.Valid() && finish.Valid() && pack.RealInput() == realInput && !pack.RealOutput());
            require(!finish.RealInput() && finish.RealOutput() == !realInput);
            require(pack.InputLength() == rows * (realInput ? n : n / 2 + 1));
            require(finish.OutputLength() == rows * (realInput ? n / 2 + 1 : n));
            require(pack.OutputLength() == rows * pack.inner && finish.InputLength() == pack.OutputLength());
            require(pack.CoefficientLength() == n && finish.CoefficientLength() == n);
            pack.inner /= 2;
            require(!pack.Valid());
        }
        require(fft1d::PlanRealChirp(9001, realInput).GroupRows(33) == 17);
        require(fft1d::PlanRealChirp(18002, realInput).GroupRows(33) == 17);
    }
    for (int n : {8193, 9001, 9009, 10000, 18002, 262144, 524309, 1 << 27}) {
        const int k = n % 2 ? n : n / 2;
        for (int batch : {1, 3, 16, 33, 117, 211, 8192, INT32_MAX}) {
            auto p = OpParam::PlanRealDecomposition(n, false);
            const int rows = p.prepare.GroupRows(batch);
            require(rows >= 1 && rows <= batch && (rows == 1 || int64_t(rows) * k <= (1 << 20)));
            for (int size : {rows, batch % rows}) {
                if (!size)
                    continue;
                p.prepare.rows = p.finish.rows = size;
                require(p.prepare.Valid() && p.finish.Valid());
                require(p.prepare.InputLength() == size * (n / 2 + 1) && p.prepare.OutputLength() == size * k);
                require(p.finish.InputLength() == size * k && p.finish.OutputLength() == size * n);
                require(p.prepare.CoefficientLength() == (n % 2 ? 1 : k));
                auto forward = OpParam::PlanRealDecomposition(n, true);
                forward.prepare.rows = forward.finish.rows = size;
                require(forward.prepare.Valid() && forward.finish.Valid());
                require(forward.prepare.RealInput() && !forward.finish.RealOutput());
                require(forward.prepare.InputLength() == size * n && forward.prepare.OutputLength() == size * k);
                require(forward.finish.InputLength() == size * k &&
                        forward.finish.OutputLength() == size * (n / 2 + 1));
                require(forward.finish.CoefficientLength() == (n % 2 ? 1 : k));
            }
        }
    }
    require(OpParam::PlanRealDecomposition(9009, true).prepare.GroupRows(117) == 59);
    require(OpParam::PlanRealDecomposition(10000, true).prepare.GroupRows(211) == 106);
    auto axis = OpParam::PlanRealDecomposition(1 << 27, false);
    axis.prepare.rows = 8;
    require(!axis.prepare.Valid());
}

static void Check2DC2CGroups()
{
    using fft2d::C2CGroupSize;
    require(C2CGroupSize(8192, 8192, 1) == 1);
    require(C2CGroupSize(16384, 16384, 2) == 1);
    require(C2CGroupSize(16384, 16384, INT32_MAX) == 1);
    require(C2CGroupSize(8193, 8193, 3) == 3);
    require(C2CGroupSize(8193, 8193, 4) == 0);
    require(C2CGroupSize(128, 192, 16) == 16);
    require(C2CGroupSize(1 << 27, 1 << 27, INT32_MAX) == 0);
    for (int64_t h : {1, 7, 16, 97, 257, 8192}) {
        for (int64_t w : {1, 2, 16, 255, 8113, 8192}) {
            const int64_t n = C2CGroupSize(h, w, INT32_MAX);
            require(n > 0 && n < INT32_MAX && n * h * w % 4 == 0);
            require(n * h * OpParam::C2CAlignedRowFloats(w) <= INT32_MAX);
            require(n * w * OpParam::C2CAlignedRowFloats(h) <= INT32_MAX);
            require(C2CGroupSize(h, w, n) == n);
            require(C2CGroupSize(w, h, 2 * n + 1) == n);
        }
    }
    const int64_t group = C2CGroupSize(8192, 16, 8192);
    require(group > 0 && group < 8192);
}

int main(int argc, char** argv)
{
    Check2DC2CGroups();
    CheckHermitianSplits();
    CheckForwardSplits();
    CheckC2CStripeChirp();
    CheckRealGroups();
    for (int n : {8193, 9001, 9009, 10000, 12012, 18002, 262144, 1 << 27})
        require(fft::a5::UseRealDecomposition(n, 16, false));
    for (int n : {8192, 16384, 32768, 65536, 131072}) {
        require(!fft::a5::UseRealDecomposition(n, 256, false));
        require(fft::a5::UseRealDecomposition(n, 256, true) == (n > 8192));
    }
    require(!fft::a5::UseRealDecomposition(9009, 0, false));
    require(!fft::a5::UseRealDecomposition((1 << 27) + 1, 1, false));
    for (int n = 1; n <= 9000; ++n)
        require(fft1d::DirectC2C(n, 1) && fft1d::DirectC2C(n, 256));
    require(!fft1d::DirectC2C(9001, 1) && !fft1d::DirectC2C(9009, 1));
    require(!fft1d::DirectC2C(9000, INT32_MAX / 18000 + 1));
    for (int n : {9001, 9009, 9024, 259616, 524309, 12400927, 134217689}) {
        auto p = PlanSplit(n);
        for (int batch : {1, 3, 16, 33, 65, 117, 256, 8192, INT32_MAX}) {
            p.rows = p.GroupRows(batch);
            require(p.rows >= 1 && p.rows <= batch && p.Valid());
            require(p.InputLength() == n * p.rows && p.OutputLength() == (p.factor ? n : p.inner) * p.rows);
            require(p.rows == 1 || p.OutputLength() <= (1 << 20));
            if (batch % p.rows) {
                p.rows = batch % p.rows;
                require(p.Valid());
            }
        }
        p.rows = INT32_MAX / (2 * std::max(n, p.inner)) + 1;
        require(!p.Valid());
    }
    require(PlanSplit(9024).factor == 2 && PlanSplit(9009).factor == 3);
    require(PlanSplit(24576).factor == 128 && PlanSplit(28672).factor == 128);
    require(fft1d::PlanC2CDecomposition(24576, orderedFactorize(24576), 4).factor == 3);
    require(fft1d::PlanC2CDecomposition(28672, orderedFactorize(28672), 4).factor == 4);
    const fft1d::C2CResources cores{64, 32};
    require(fft1d::PlanC2CDecomposition(32452, orderedFactorize(32452), 1, false, cores).factor == 4);
    require(fft1d::PlanC2CDecomposition(31232, orderedFactorize(31232), 1, false, cores).factor == 128);
    require(fft1d::PlanC2CDecomposition(31232, orderedFactorize(31232), 2, false, cores).factor == 128);
    require(fft1d::PlanC2CDecomposition(31232, orderedFactorize(31232), 16, false, cores).factor == 4);
    require(PlanSplit(32 * 8113).factor == 32 && PlanSplit(32 * 8505).factor == 32);
    require(PlanSplit(12400927).factor == 7 && PlanSplit(1331 * 1331).factor == 1331);
    require(PlanSplit(9001).inner == 32768 && PlanSplit(18002).inner == 9001);
    require(PlanSplit(134217689).inner == (1 << 28) && PlanSplit(1 << 28).factor == 16384);
    if (argc == 2 && std::string(argv[1]) == "--long-c2c") {
        CheckAllLongC2CLengths();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--long-decomposition") {
        CheckAllLongC2CLengths();
        CheckAllLongRealLengths();
        return 0;
    }
    using Pass = OpParam::MixedCommonPass;
    using Route = fft1d::Real2dAxisRoute;
    require(fft1d::SelectReal2dAxis(251, 251, Pass::Real, false, true) == Route::Native);
    require(fft1d::SelectReal2dAxis(64, 6000, Pass::Complex, false) == Route::Native);
    require(fft1d::SelectReal2dAxis(58, 37, Pass::Real, false) == Route::Native);
    require(fft1d::SelectReal2dAxis(64, 128, Pass::Hermitian, true) == Route::RegBase);
    require(fft1d::SelectReal2dAxis(64, 1024, Pass::Complex, false) == Route::RegBase);
    require(fft1d::SelectReal2dAxis(16, 1984, Pass::Complex, false) == Route::Mixed);
    require(fft1d::SelectReal2dAxis(490, 512, Pass::Real, false) == Route::Mixed);
    require(fft1d::SelectReal2dAxis(490, 513, Pass::Real, false) == Route::Native);
    require(fft1d::SelectReal2dAxis(875, 256, Pass::Hermitian, true) == Route::Native);
    require(fft1d::SelectReal2dAxis(928, 928, Pass::Real, false, true) == Route::Mixed);
    require(fft1d::SelectReal2dAxis(128, 193, Pass::Real, false) == Route::RegBase);
    for (auto pass : {Pass::Real, Pass::Hermitian}) {
        for (bool inverse : {false, true}) {
            const auto route = [pass, inverse](int n, int rows) {
                return fft1d::SelectReal2dAxis(n, rows, pass, inverse);
            };
            require(route(45, 128) == Route::Mixed && route(45, 129) == Route::Native);
            require(route(49, 64) == Route::Native && route(35, 31) == Route::Native);
            require(route(48, 512) == Route::Mixed && route(48, 513) == Route::Native);
            require(route(70, 128) == Route::Native && route(110, 128) == Route::Native);
            require(route(350, 127) == Route::Native && route(350, 128) == Route::Mixed);
            require(route(1008, 512) == Route::Mixed && route(1008, 513) == Route::Native);
        }
    }
    require(fft1d::SelectReal2dAxis(32, 31, Pass::Complex, false) == Route::Native);
    require(fft1d::SelectReal2dAxis(32, 32, Pass::Complex, false) == Route::RegBase);
    require(fft1d::SelectReal2dAxis(32, 4096, Pass::Complex, true) == Route::RegBase);
    require(fft1d::SelectReal2dAxis(32, 4097, Pass::Complex, true) == Route::Native);
    for (auto pass : {Pass::Real, Pass::Hermitian}) {
        for (bool inverse : {false, true}) {
            for (int n : {100, 135, 928, 1037, 1573, 5400, 7007}) {
                OpParam::FftMixedCommon p{n, 8201, pass, inverse, false, true, true, true};
                OpParam::MixedCommonTiling t{};
                if (n > 1024)
                    require(fft1d::SelectReal2dAxis(n, p.rows, pass, inverse) == Route::Mixed);
                require(OpParam::BuildMixedCommonTiling(p, t));
                if (n % 2)
                    require(t.tail == 0 && t.rowGroup == 8);
                const int spectrum = 2 * (n / 2 + 1);
                require(OpParam::MixedCommonFloats(p, pass == Pass::Real) == spectrum * p.rows);
                require(OpParam::MixedCommonFloats(p, pass != Pass::Real) == n * p.rows);
                int factors = (1 << t.radix2Stages) * (t.tail ? t.tail : 1);
                for (int stage = 0; stage < t.oddStages; ++stage)
                    factors *= t.radix[stage];
                require(factors == (n % 2 ? n : n / 2));
                require(t.rowGroup * (pass == Pass::Real ? spectrum : n) % 8 == 0);
            }
        }
    }
    require(fft1d::SelectReal2dAxis(5400, 200000, Pass::Real, false) == Route::Native);
    require(!OpParam::ValidMixedCommon({257, 10, Pass::Hermitian, true, false, true, true, true}));
    // All eligible lengths must fit their selected dynamic layout; boundaries
    // change the number of buffers, never fall back just because rows == 1.
    for (int n = 32; n <= 8192; n += 32) {
        if (!OpParam::MixedCommonLength(n))
            continue;
        for (auto pass :
             {OpParam::MixedCommonPass::Complex, OpParam::MixedCommonPass::Real, OpParam::MixedCommonPass::Hermitian}) {
            OpParam::FftMixedCommon p{n, 193, pass, pass == OpParam::MixedCommonPass::Hermitian};
            auto plan = OpParam::SelectMixedCommonTile(p);
            require(plan.rows >= 1 && plan.buffers >= 2 && plan.buffers <= 4);
            require(plan.buffers * plan.capacity + 2 * n <= 54272 && plan.capacity % 8 == 0);
            const int stride = (pass == OpParam::MixedCommonPass::Complex ? 2 * n : n) + 128;
            require(plan.rows * stride <= plan.capacity && (plan.rows + 1) * stride > plan.capacity);
            if (pass == OpParam::MixedCommonPass::Complex)
                require(plan.key == (n <= 2944 ? 19 : n <= 6720 ? 22 : 26));
            else
                require(plan.key == (n > 5312 && n <= 6688 ? 25 : 21));
            // Key 26 computes one complex row, so its DMA tile must also contain exactly one row.
            if (plan.key == 26)
                require(pass == OpParam::MixedCommonPass::Complex && plan.rows == 1);
            p.rows = 0;
            require(OpParam::SelectMixedCommonTile(p).key == -1);
            require(OpParam::SelectMixedCommonTile(p).buffers == 0);
        }
    }
    for (int n : {16, 60, 81, 875, 1573, 5400}) {
        OpParam::FftMixedCommon p{n, 16384, OpParam::MixedCommonPass::Complex, false, true};
        OpParam::MixedCommonTiling tiling{};
        require(OpParam::BuildMixedCommonTiling(p, tiling));
        require(OpParam::SelectMixedCommonTile(p).rows > 0);
        int product = 1 << tiling.radix2Stages;
        for (int i = 0; i < tiling.oddStages; ++i)
            product *= tiling.radix[i];
        require(product == n);
    }
    require(!OpParam::ValidMixedCommon({257, 32, OpParam::MixedCommonPass::Complex, false, true}));
    struct TailCase {
        int n, tail;
    };
    // These off-grid lengths continue to use the general prime-factor strategy.
    const TailCase cases[] = {{16 * 23, 0},    {16 * 29, 29},   {16 * 49, 0},    {16 * 51, 51},   {16 * 89, 89},
                              {16 * 105, 0},   {16 * 119, 119}, {16 * 121, 121}, {16 * 123, 123}, {16 * 127, 127},
                              {16 * 129, 43},  {16 * 215, 43},  {16 * 217, 31},  {16 * 255, 85},  {16 * 251, 251},
                              {24 * 131, 131}, {465, 93},       {393, 0},        {637, 0},        {257, 0},
                              {133, 0},        {161, 0}};
    for (const auto& c : cases) {
        OpParam::FftMixedCommon p{c.n, 3, OpParam::MixedCommonPass::Complex, false, true, true};
        require(OpParam::SelectCubeTail(p).tail == c.tail);
        p.inverse = true;
        require(OpParam::SelectCubeTail(p).tail == c.tail);
        p.cubeTailAllowed = false;
        require(!OpParam::UseMixedCubeTail(p));
    }
    // Last two lengths use the factor planner beyond the measured target table.
    const TailCase targets[] = {{736, 23}, {1760, 55}, {5440, 85}, {8032, 251}, {8160, 0}, {8352, 87}, {8832, 0}};
    for (const auto& c : targets) {
        OpParam::FftMixedCommon p{c.n, c.n, OpParam::MixedCommonPass::Complex, false, false, true};
        require(OpParam::SelectCubeTail(p).tail == c.tail);
    }
    int hostCoverageCases = 0;
    constexpr int lastComplexRow = 9000; // Last padded row that fits with roots and two buffers in 212 KiB.
    for (int n = 1; n <= lastComplexRow; ++n) {
        const bool power2 = (n & (n - 1)) == 0;
        for (int batch : {1, 16, 256}) {
            for (bool inverse : {false, true}) {
                OpParam::FftMixedCommon axis{n, batch, Pass::Complex, inverse, false, true};
                OpParam::MixedCommonTiling tiling{};
                const bool regBase = power2 && n >= 32;
                require(fft1d::CommonMixedEligible(n, batch, 0, inverse, true, true, true) == !regBase);
                require(OpParam::BuildMixedCommonTiling(axis, tiling) == !regBase);
                if (regBase) {
                    // A power-of-two length also has a native fallback when optimized RegBase is bypassed.
                    const auto native = fft::a5::Select(n, batch);
                    require(native == fft::a5::Route::Regbase || native == fft::a5::Route::Dft);
                } else {
                    if (power2) {
                        require(tiling.oddStages == 0 && tiling.tail == 0);
                        require(tiling.rowGroup == (n == 1 ? 4 : n == 2 ? 2 : 1));
                        require(tiling.complexRowStride == 2 * n);
                    }
                    int product = 1 << tiling.radix2Stages;
                    for (int stage = 0; stage < tiling.oddStages; ++stage) {
                        require(tiling.prev[stage] == product);
                        product *= tiling.radix[stage];
                    }
                    require(product * (tiling.tail ? tiling.tail : 1) == n);
                    require(OpParam::SelectMixedCommonTile(axis).rows > 0);
                }
                ++hostCoverageCases;
            }
        }
        OpParam::FftMixedCommon p{n, 17, OpParam::MixedCommonPass::Complex, false, false, true};
        const auto cube = OpParam::SelectCubeTail(p);
        if (n % 32 == 0) {
            auto axis = p;
            axis.inverse = true;
            require(OpParam::SelectCubeTail(axis).tail == cube.tail);
            axis.complex2dAxis = true;
            axis.rows = 9173;
            require(OpParam::SelectCubeTail(axis).tail == (n <= 8192 ? cube.tail : 0));
            axis.pass = OpParam::MixedCommonPass::Real;
            require(!OpParam::UseMixedCubeTail(axis));
        }
        OpParam::MixedCommonTiling t{};
        const bool eligible = OpParam::BuildMixedCommonTiling(p, t);
        require(eligible == fft1d::CommonMixedEligible(n, 17, 0, false, true, true, true));
        if (eligible) {
            int prefix = 1 << t.radix2Stages;
            for (int i = 0; i < t.oddStages; ++i) {
                require(t.prev[i] == prefix);
                prefix *= t.radix[i];
            }
            require(prefix * (cube.tail ? cube.tail : 1) == n);
        }
        require(cube.rowsPerAivTile == 1 && t.rowsPerAivTile == 1);
        if (!cube.tail)
            continue;
        require(eligible && t.tail == cube.tail && t.outBlocks == cube.outBlocks && t.kBlocks == cube.kBlocks);
        require(OpParam::MixedCommonCoeffFloats(p) ==
                OpParam::CubeWeightOffset(n) + 2 * cube.width * cube.width * cube.kBlocks * cube.outBlocks);
        require(OpParam::CubeWeightOffset(n) % 8 == 0);
        if (cube.direct) {
            require(n / cube.tail == 32 && cube.tail < 129);
        } else {
            const int rowFloats = (2 * n + 511) / 512 * 512;
            // One pack slot plus one result slot for a single output block, two for blocked output.
            const int slots = cube.outBlocks == 1 ? 2 : 3;
            require(3 * rowFloats + slots * 4 * cube.lanes * cube.width <= OpParam::MIXED_ARENA_FLOATS);
            require(64 * cube.lanes * cube.kBlocks * cube.width <= 128 * 1024);
        }
    }
    for (auto n : {257, 393, 637, 514, 1799, 8191})
        require(fft1d::CommonMixedEligible(n, 17, 0, true, true, true, true));
    for (auto n : {0, 128, lastComplexRow + 1, 16384, INT32_MAX})
        require(!fft1d::CommonMixedEligible(n, 17, 0, false, true, true, true));
    require(!fft1d::CommonMixedEligible(INT64_MAX, 1, 0, false, true, true, true));
    require(fft1d::CommonMixedEligible(8832, 1, 0, false, true, true));
    require(!OpParam::ValidMixedCommon({8832, 1, Pass::Complex, false, true, true}));
    require(!OpParam::ValidMixedCommon({8832, 1, Pass::Real, false, false, true}));
    require(!OpParam::ValidMixedCommon({8832, 1, Pass::Hermitian, true, false, true}));
    require(!fft1d::CommonMixedEligible(465, 0, 0, false, true, true, true));
    const int maxComplexRows = INT32_MAX / (2 * lastComplexRow);
    require(fft1d::CommonMixedEligible(lastComplexRow, maxComplexRows, 0, false, true, true, true));
    require(!fft1d::CommonMixedEligible(lastComplexRow, maxComplexRows + 1, 0, false, true, true, true));
    for (int n : {511, 1023}) {
        const bool inverse = n == 511;
        const int dtsRows = inverse ? 261121 : 260865;
        const int maxRows = INT32_MAX / (2 * n);
        for (int rows : {8192, 8193, dtsRows, maxRows}) {
            require(fft1d::CommonMixedEligible(n, rows, 0, inverse, true, true, true));
            OpParam::MixedCommonTiling t{};
            require(OpParam::BuildMixedCommonTiling({n, rows, Pass::Complex, inverse, false, true}, t));
            require(t.rows == rows && t.n == n && t.inverse == inverse);
        }
        require(!fft1d::CommonMixedEligible(n, maxRows + 1, 0, inverse, true, true, true));
    }
    int count = 0;
    for (int k = 1; k <= 256; ++k)
        for (int pass = 0; pass < 3; ++pass) {
            const int n = 32 * k;
            const bool inv = pass == 2;
            OpParam::FftMixedCommon p{n, 7, static_cast<OpParam::MixedCommonPass>(pass), inv};
            OpParam::MixedCommonTiling t{};
            bool mixed = (n & (n - 1)) != 0;
            require(OpParam::BuildMixedCommonTiling(p, t) == mixed);
            require(fft1d::CommonMixedEligible(n, 7, pass, inv, true, true) == (mixed && (pass == 0 || n > 1024)));
            if (mixed) {
                int product = 1 << t.radix2Stages;
                for (int i = 0; i < t.oddStages; ++i) {
                    require(t.prev[i] == product);
                    product *= t.radix[i];
                }
                require(product == (pass == 0 ? n : n / 2));
                require(t.twoFrequencies == (n >= 1824));
            }
            ++count;
        }
    for (auto n : {0, 31, 33, 8193, 16384})
        require(!fft1d::CommonMixedEligible(n, 1, 0, false, true, true));
    for (auto b : {0, 8193})
        require(!fft1d::CommonMixedEligible(352, b, 0, false, true, true));
    require(!fft1d::CommonMixedEligible(352, 1, 0, false, false, true));
    require(!fft1d::CommonMixedEligible(352, 1, 0, false, true, false));
    require(!fft1d::CommonMixedEligible(1536, 1, 1, true, true, true));
    require(!fft1d::CommonMixedEligible(1536, 1, 2, false, true, true));
    int realCases = 0, realScanCases = 0;
    for (int n = 1; n <= 8192; ++n) {
        const bool odd = n % 2 != 0;
        const int complexSize = odd ? n : n / 2;
        const bool cubeRange = n >= 96 && (n & (n - 1)) != 0;
        require(OpParam::RealMixedLength(n) == cubeRange);
        for (int batch : {1, 3, 7, 8, 16, 193, 256, 8192}) {
            for (auto pass : {OpParam::MixedCommonPass::Real, OpParam::MixedCommonPass::Hermitian}) {
                const bool inverse = pass == OpParam::MixedCommonPass::Hermitian;
                const bool shortReal = n < 96 && n != 32 && n != 64;
                const bool publicEligible = cubeRange || shortReal;
                const bool allowCube = OpParam::RealMixedLength(n, true);
                require(allowCube == publicEligible);
                OpParam::FftMixedCommon p{n, batch, pass, inverse, false, allowCube};
                if (shortReal) {
                    require(!fft1d::CommonMixedEligible(n, batch, int(pass), !inverse, true, true, true));
                    require(!fft1d::CommonMixedEligible(n, batch, int(pass), inverse, false, true, true));
                    require(!fft1d::CommonMixedEligible(n, batch, int(pass), inverse, true, false, true));
                    const int maxRows = INT32_MAX / (2 * (n / 2 + 1));
                    require(fft1d::CommonMixedEligible(n, maxRows, int(pass), inverse, true, true, true));
                    require(!fft1d::CommonMixedEligible(n, maxRows + 1, int(pass), inverse, true, true, true));
                }
                const auto cube = OpParam::SelectCubeTail(p);
                OpParam::MixedCommonTiling t{};
                const bool valid = OpParam::BuildMixedCommonTiling(p, t);
                require(t.rowsPerAivTile >= 1);
                require(fft1d::CommonMixedEligible(n, batch, int(pass), inverse, true, true, allowCube) ==
                        publicEligible);
                require(valid == publicEligible);
                ++realScanCases;
                if (batch == 1 || batch == 16 || batch == 256)
                    ++hostCoverageCases;
                if (!valid) {
                    require(cube.tail == 0);
                    require(fft::a5::SupportsRealRegBase(n, batch));
                    continue;
                }
                const int spectrumFloats = 2 * (n / 2 + 1);
                const int outputFloats = inverse ? n : spectrumFloats;
                require(OpParam::MixedCommonFloats(p, !inverse) == p.rows * spectrumFloats);
                require(OpParam::MixedCommonFloats(p, inverse) == p.rows * n);
                if (odd)
                    require(t.rowGroup == 8 && (shortReal || t.rowsPerAivTile == 1));
                if (shortReal) {
                    require(t.rowGroup % t.rowsPerAivTile == 0);
                    const int largest = OpParam::LargestPrimeFactor(complexSize);
                    require(t.tail == (largest >= 29 ? largest : 0));
                    if (t.tail) {
                        const int needed = t.rowsPerAivTile * (complexSize / t.tail);
                        require(cube.lanes == (needed <= 8 ? 8 : needed <= 16 ? 16 : 32));
                        require(t.realCubePipeline && (batch < t.rowGroup || t.rowsPerAivTile == t.rowGroup));
                    }
                }
                if (OpParam::FixedRealTargetTail(p) < 0)
                    require((t.rowGroup * outputFloats) % 8 == 0);
                int prefix = 1 << t.radix2Stages;
                for (int s = 0; s < t.oddStages; ++s) {
                    require(t.prev[s] == prefix && t.radix[s] >= 3 && t.radix[s] <= complexSize);
                    prefix *= t.radix[s];
                }
                require(prefix * (t.tail ? t.tail : 1) == complexSize);
                require(t.tail == cube.tail);
                const auto tile = OpParam::SelectMixedCommonTile(p);
                const int stride = (2 * complexSize + 135) / 8 * 8;
                require(tile.rows > 0 && tile.rows * stride <= tile.capacity);
                require(tile.buffers * tile.capacity + 2 * n <= 54272);
                if (!cube.tail) {
                    require(t.rowsPerAivTile == 1 && t.realCubePipeline == 0);
                    continue;
                }
                require(!cube.direct && t.rowGroup == (odd ? 8 : 4));
                if (!shortReal)
                    require(cube.rowsPerAivTile == 1 || cube.rowsPerAivTile == 2);
                require(t.rowsPerAivTile == cube.rowsPerAivTile);
                require(RealTileBytes(p, cube, t.realCubePipeline) <= 212 * 1024);
                require(64 * cube.lanes * cube.kBlocks * cube.width <= 128 * 1024);
                require(OpParam::MixedCommonCoeffFloats(p) ==
                        OpParam::CubeWeightOffset(n) + 2 * cube.width * cube.width * cube.kBlocks * cube.outBlocks);
                if (t.realCubePipeline) {
                    require(cube.kBlocks == 1 && cube.outBlocks == 1 && cube.rowsPerAivTile * prefix <= cube.lanes);
                    p.allowRealCubePipeline = false;
                    require(!OpParam::UseRealCubePipeline(p, cube));
                }
                if (!shortReal && cube.rowsPerAivTile == 2)
                    require(prefix == 16 && cube.lanes == 32 && batch >= 8);
                ++realCases;
                p.inverse = !inverse;
                require(!OpParam::UseMixedCubeTail(p));
                p.inverse = inverse;
                p.cubeTailAllowed = false;
                require(!OpParam::UseMixedCubeTail(p));
            }
        }
    }
    for (auto pass : {Pass::Real, Pass::Hermitian}) {
        struct OddTileCase {
            int n, buffers, rows;
        };
        const OddTileCase boundaries[] = {{2943, 4, 2}, {2945, 3, 2}, {3819, 3, 2},
                                          {3825, 3, 1}, {6731, 3, 1}, {6741, 2, 1}};
        for (const auto& c : boundaries) {
            OpParam::FftMixedCommon p{c.n, 16, pass, pass == Pass::Hermitian, false, true};
            const auto tile = OpParam::SelectMixedCommonTile(p);
            require(tile.buffers == c.buffers && tile.rows == c.rows);
        }
        const TailCase batchBoundaries[] = {{96, 0}, {1037, 61}, {1081, 47}, {1215, 0}, {2848, 89}};
        for (const auto& c : batchBoundaries) {
            const int n = c.n;
            const int maxRows = INT32_MAX / (2 * (n / 2 + 1));
            OpParam::FftMixedCommon p{n, 8192, pass, pass == Pass::Hermitian, false, true};
            for (int rows : {0, 8192, 8193, 260865, maxRows, maxRows + 1}) {
                p.rows = rows;
                const bool fits = rows > 0 && rows <= maxRows;
                require(fft1d::CommonMixedEligible(n, rows, int(pass), p.inverse, true, true, true) == fits);
                OpParam::MixedCommonTiling t{};
                require(OpParam::BuildMixedCommonTiling(p, t) == fits);
                require(OpParam::UseMixedCubeTail(p) == (fits && c.tail != 0));
                if (fits)
                    require(t.rows == rows && t.pass == int(pass) && t.tail == c.tail);
            }
        }
    }
    for (int n : {0, 514, 1024, 8193})
        require(!OpParam::UseMixedCubeTail({n, 8192, OpParam::MixedCommonPass::Real, false, false, true}));
    const TailCase realFallback[] = {{1424, 89}, {2096, 131}, {1057, 151}, {262, 0}, {1050, 0}, {4128, 129}, {928, 29}};
    for (const auto& c : realFallback) {
        for (auto pass : {OpParam::MixedCommonPass::Real, OpParam::MixedCommonPass::Hermitian}) {
            OpParam::FftMixedCommon p{c.n, 193, pass, pass == OpParam::MixedCommonPass::Hermitian, false, true};
            require(OpParam::FixedRealTargetTail(p) == -1 && OpParam::SelectCubeTail(p).tail == c.tail);
            require(fft1d::CommonMixedEligible(c.n, p.rows, int(pass), p.inverse, true, true, true));
            require(!fft1d::CommonMixedEligible(c.n, p.rows, int(pass), !p.inverse, true, true, true));
        }
    }
    for (int n : {58, 94})
        require(fft1d::CommonMixedEligible(n, 193, 1, false, true, true, true));
    // Validate the actual public entry, capacity and kernel schedule for both directional tables.
    for (int n = 32; n <= 8192; n += 32) {
        for (auto pass : {OpParam::MixedCommonPass::Real, OpParam::MixedCommonPass::Hermitian}) {
            OpParam::FftMixedCommon p{n, n, pass, pass == OpParam::MixedCommonPass::Hermitian, false, true};
            const int tail = OpParam::FixedRealTargetTail(p);
            if (!OpParam::MixedCommonLength(n)) {
                require(tail == -1);
                continue;
            }
            require(tail >= 0 && fft1d::CommonMixedEligible(n, n, int(pass), p.inverse, true, true, true));
            const auto cube = OpParam::SelectCubeTail(p);
            OpParam::MixedCommonTiling t{};
            require(OpParam::BuildMixedCommonTiling(p, t) && t.tail == tail && cube.tail == tail);
            int prefix = 1 << t.radix2Stages;
            for (int stage = 0; stage < t.oddStages; ++stage)
                prefix *= t.radix[stage];
            require(prefix * (t.tail ? t.tail : 1) == n / 2);
            if (!t.tail) {
                require(t.rowGroup == 1);
                continue;
            }
            const bool whole = cube.kBlocks == 1 && cube.outBlocks == 1;
            require(RealTileBytes(p, cube, t.realCubePipeline) <= 212 * 1024);
            require(64 * cube.lanes * cube.kBlocks * cube.width <= 128 * 1024);
            if (t.realCubePipeline == 1) {
                require(whole && cube.rowsPerAivTile * prefix <= cube.lanes);
                p.allowRealCubePipeline = false;
                require(OpParam::BuildMixedCommonTiling(p, t) && t.realCubePipeline == 0);
            }
        }
    }
    if (argc > 1) {
        std::ofstream scan(argv[1]);
        require(bool(scan));
        scan << "n,batch,direction,route,candidate_tail,prefix,tail,rows_per_aiv_tile,j,t,k_blocks,out_blocks,cube_ub_"
                "bytes,cube_l1_bytes,"
                "tiling_key,real_kernel_schedule\n";
        for (int n = 32; n <= 8192; n += 32) {
            for (auto pass : {OpParam::MixedCommonPass::Real, OpParam::MixedCommonPass::Hermitian}) {
                OpParam::FftMixedCommon p{n, n, pass, pass == OpParam::MixedCommonPass::Hermitian, false, true};
                const auto cube = OpParam::SelectCubeTail(p);
                const auto candidate = OpParam::SelectRealCubeCandidate(p);
                const bool power2 = (n & (n - 1)) == 0;
                const bool mixed = fft1d::CommonMixedEligible(n, n, int(pass), p.inverse, true, true, true);
                const char* route = power2 ? "power2" : !mixed ? "dft" : cube.tail ? "cube" : "mixed_vec";
                const int ub = cube.tail ? RealTileBytes(p, cube, OpParam::UseRealCubePipeline(p, cube)) : 0;
                const int l1 = cube.tail ? 64 * cube.lanes * cube.kBlocks * cube.width : 0;
                scan << n << ',' << n << ',' << (pass == OpParam::MixedCommonPass::Real ? "r2c" : "c2r") << ',' << route
                     << ',' << candidate.tail << ',' << (candidate.tail ? n / (2 * candidate.tail) : 0) << ','
                     << cube.tail << ',' << cube.rowsPerAivTile << ',' << cube.lanes << ',' << cube.width << ','
                     << cube.kBlocks << ',' << cube.outBlocks << ',' << ub << ',' << l1 << ','
                     << (cube.tail ? cube.TilingKey() : 0) << ',' << OpParam::UseRealCubePipeline(p, cube) << '\n';
            }
        }
        require(bool(scan));
    }
    require(hostCoverageCases == (lastComplexRow + 8192) * 3 * 2);
    std::cout << "HOST_PASS positive_grid=" << count << " cube_axis_lengths=" << lastComplexRow
              << " real_scan_cases=" << realScanCases << " real_cube_cases=" << realCases
              << " host_1d_route_cases=" << hostCoverageCases << '\n';
}
