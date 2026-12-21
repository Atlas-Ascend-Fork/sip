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
#include <cstdint>
#include <initializer_list>
#include <string>
#include <tuple>
#include "fft_c2c_row_layout.h"
#include "fft_real_target_routes.h"
namespace AsdSip::OpParam {
enum class MixedCommonPass : int32_t { Complex, Real, Hermitian };
struct FftMixedCommon {
    int64_t n = 0, rows = 0;
    MixedCommonPass pass = MixedCommonPass::Complex;
    bool inverse = false;
    bool complex2dAxis = false;
    bool cubeTailAllowed = false;
    bool allowRealCubePipeline = true;
    bool real2dAxis = false;
    // Internal storage only; the public FFT length and factorization remain n.
    bool alignedComplexRows = false;
    bool alignedRealOutput = false;
    // Keep one row per AIV, but store alternate rows in separate phases.
    bool phasedRealOutput = false;
    // Standalone C2R host choice, made once before allocating the weight table.
    int32_t hermitianTail = -1;
    // Only a contiguous row passed to the fused 2D column stages.
    bool fused2dRow = false;
    bool operator==(const FftMixedCommon& p) const
    {
        return n == p.n && rows == p.rows && pass == p.pass && inverse == p.inverse &&
               complex2dAxis == p.complex2dAxis && cubeTailAllowed == p.cubeTailAllowed &&
               allowRealCubePipeline == p.allowRealCubePipeline && real2dAxis == p.real2dAxis &&
               alignedComplexRows == p.alignedComplexRows && alignedRealOutput == p.alignedRealOutput &&
               phasedRealOutput == p.phasedRealOutput && hermitianTail == p.hermitianTail && fused2dRow == p.fused2dRow;
    }
    std::string ToString() const
    {
        return "FftMixedCommon n=" + std::to_string(n) + " rows=" + std::to_string(rows) +
               " pass=" + std::to_string(int(pass));
    }
};
inline bool MixedCommonLength(int64_t n) { return n >= 32 && n <= 8192 && n % 32 == 0 && (n & (n - 1)) != 0; }
constexpr int MIXED_ARENA_FLOATS = 212 * 1024 / sizeof(float);
constexpr int64_t MixedRowStride(int64_t dataFloats) { return (dataFloats + 128 + 7) / 8 * 8; }
inline bool ComplexMixedAxisFits(const FftMixedCommon& p)
{
    if (p.n < 1 || p.n > MIXED_ARENA_FLOATS / 2 || (p.complex2dAxis && p.n > 8192))
        return false;
    // RowsTileAdaptive keeps the full roots and at least two aligned row buffers.
    const int64_t rowFloats = 2 * p.n;
    return rowFloats + 2 * MixedRowStride(rowFloats) <= MIXED_ARENA_FLOATS;
}
inline int LargestPrimeFactor(int value)
{
    int largest = 1;
    for (int d = 2; d * d <= value; ++d) {
        while (value % d == 0) {
            largest = d;
            value /= d;
        }
    }
    return value > 1 ? value : largest;
}
inline int RealFftSize(int n) { return n % 2 ? n : n / 2; }
constexpr int REAL_MIXED_MIN_LENGTH = 96;
inline bool RealMixedLength(int64_t n, bool standaloneReal = false)
{
    // Keep fused RegBase for powers of two from 32 onwards.
    return n >= (standaloneReal ? 1 : REAL_MIXED_MIN_LENGTH) && n <= 8192 && (n < 32 || (n & (n - 1)) != 0);
}
// The half-spectrum has floor(N/2)+1 complex values per standalone row.
inline bool RealMixedRowsFit(const FftMixedCommon& p)
{
    const int64_t stride = p.real2dAxis ? 2 * p.n : 2 * (p.n / 2 + 1);
    return p.rows >= 1 && p.rows <= INT32_MAX / stride;
}
inline int FixedRealTargetTail(const FftMixedCommon& p)
{
    if (!p.cubeTailAllowed || p.rows != p.n || !MixedCommonLength(p.n))
        return -1;
    if (p.pass == MixedCommonPass::Hermitian && p.inverse) {
        if (p.n == 1632)
            return 51;
        if (p.n == 4000)
            return 125;
    } else if (p.pass != MixedCommonPass::Real || p.inverse) {
        return -1;
    }
    return REAL_TARGET_TAILS[p.n / 32 - 1];
}
struct CubeTailPlan {
    int tail = 0, lanes = 0, width = 0, kBlocks = 0, outBlocks = 0;
    bool direct = false;
    int rowsPerAivTile = 1;
    int TilingKey() const { return direct ? width : 1000 + 100 * (lanes / 8) + width; }
};
// The caller has checked that the complex row fits in UB.
inline int SelectOddTailFactor(int n)
{
    int odd = n;
    while (odd % 2 == 0)
        odd /= 2;
    if (odd == 1)
        return 0;
    int factors[9] = {}, count = 0; // 3^9 exceeds the supported axis length.
    for (int d = 3; d * d <= odd; d += 2) {
        while (odd % d == 0) {
            factors[count++] = d;
            odd /= d;
        }
    }
    if (odd > 1)
        factors[count++] = odd;
    const int largest = factors[--count];
    if (largest > 129)
        return largest < 257 ? largest : 0;
    int tail = largest;
    // Once the smallest factor is <= 7, a composite needs a largest prime >= 17.
    while (count > 0) {
        const int d = factors[--count];
        if (largest < 17 && d <= 7)
            break;
        if (tail * d < 129)
            tail *= d;
    }
    return tail == largest && largest <= 23 ? 0 : tail;
}
// For each target axis N = 32 * k, store its measured C2C tail (zero selects Vec).
// Both directions share the measured table. Other lengths use the factor-based planner.
inline int CubeTailFactorForLength(int n)
{
    static constexpr uint8_t targetTails[] = {
        0,   0,   0,   0,  0,   0,   0,   0,  0,   0,   0,   0,  0,   0,   0,   0, // k = 1..16
        0,   0,   0,   0,  0,   0,   23,  0,  0,   0,   0,   0,  29,  0,   31,  0, // k = 17..32
        33,  0,   0,   0,  37,  0,   39,  0,  41,  0,   43,  0,  0,   0,   47,  0, // k = 33..48
        0,   0,   51,  0,  53,  0,   55,  0,  57,  0,   59,  0,  61,  31,  0,   0, // k = 49..64
        65,  0,   67,  0,  69,  0,   71,  0,  73,  0,   0,   0,  77,  0,   79,  0, // k = 65..80
        0,   0,   83,  0,  85,  43,  87,  0,  89,  0,   91,  0,  93,  47,  95,  0, // k = 81..96
        97,  0,   99,  0,  101, 0,   103, 0,  0,   53,  107, 0,  109, 0,   111, 0, // k = 97..112
        113, 0,   115, 0,  117, 59,  119, 0,  121, 61,  123, 31, 125, 0,   127, 0, // k = 113..128
        43,  0,   131, 0,  0,   67,  0,   0,  137, 0,   139, 0,  47,  71,  0,   0, // k = 129..144
        29,  73,  0,   0,  149, 0,   151, 0,  0,   0,   31,  0,  157, 79,  53,  0, // k = 145..160
        0,   0,   163, 41, 0,   83,  167, 0,  169, 85,  57,  43, 173, 87,  0,   0, // k = 161..176
        59,  89,  179, 0,  181, 0,   61,  0,  185, 93,  187, 47, 0,   95,  191, 0, // k = 177..192
        193, 97,  0,   0,  197, 0,   199, 0,  67,  101, 29,  0,  41,  103, 0,   0, // k = 193..208
        209, 0,   211, 53, 71,  107, 43,  0,  31,  109, 73,  0,  0,   0,   223, 0, // k = 209..224
        0,   113, 227, 0,  229, 0,   0,   0,  233, 0,   47,  59, 79,  0,   239, 0, // k = 225..240
        241, 121, 0,   61, 0,   123, 0,   31, 83,  0,   251, 0,  0,   127, 0,   0, // k = 241..256
    };
    constexpr int targetCount = sizeof(targetTails) / sizeof(targetTails[0]);
    static_assert(targetCount == 256);
    if (n < 1)
        return 0;
    return n % 32 == 0 && n / 32 <= targetCount ? targetTails[n / 32 - 1] : SelectOddTailFactor(n);
}
inline int RealCubeUbBytes(int n, int rows, int lanes, int width)
{
    const int rootFloats = (2 * n + 511) / 512 * 512;
    const int rowFloats = n % 2 ? rootFloats : (n + 128 + 511) / 512 * 512;
    return 4 * (rootFloats + 2 * rows * rowFloats) + 48 * lanes * width;
}
inline bool UseRealCubePipeline(const FftMixedCommon& p, const CubeTailPlan& cube)
{
    if (!p.allowRealCubePipeline || p.pass == MixedCommonPass::Complex || !cube.tail || cube.kBlocks != 1 ||
        cube.outBlocks != 1)
        return false;
    const int prefix = RealFftSize(int(p.n)) / cube.tail;
    // A complete tile is sent to the AIC before its two FFT row buffers are reused.
    // Retain one complex prefix value per lane for each of the two in-flight tiles.
    return cube.rowsPerAivTile * prefix <= cube.lanes &&
           RealCubeUbBytes(int(p.n), cube.rowsPerAivTile, cube.lanes, cube.width) + 16 * cube.lanes <= 212 * 1024;
}
inline CubeTailPlan PlanRealCubeLayout(const FftMixedCommon& p, int tail)
{
    const int n = static_cast<int>(p.n), size = RealFftSize(n);
    if (tail < 3 || tail >= 257 || tail % 2 == 0 || size % tail != 0)
        return {};
    const int prefix = size / tail, half = tail / 2, width = (half / 16 + 1) * 16;
    const bool blocked = tail >= 129;
    const bool pairedC2R = p.pass == MixedCommonPass::Hermitian && p.inverse && p.cubeTailAllowed && !p.real2dAxis &&
                           !p.complex2dAxis;
    // Partial blocked rows use the existing zero-filled Pack and masked Restore.
    // Preserve exact groups and avoid padding a single scalar transform to eight.
    // Extend partial R2C groups only when Cube takes the largest prime itself.
    // Enlarging that prime with a small factor also increases blocked matrix work.
    const bool forward = p.pass == MixedCommonPass::Real && !p.inverse && p.cubeTailAllowed && !p.real2dAxis &&
                         !p.complex2dAxis && tail == LargestPrimeFactor(size);
    const bool partial = (pairedC2R || forward) && prefix > 1 && prefix % 8 != 0;
    // Two 16-lane real prefixes fill J=32 with one resident weight matrix.
    // Keep this tile when the two data rows and the return slots fit together.
    // Independent aligned rows use its one-row J=16 equivalent (same weights).
    if (pairedC2R && prefix == 16 && p.rows >= 8 && !blocked) {
        const CubeTailPlan twoRows{tail, 32, width, 1, 1, false, 2};
        if (UseRealCubePipeline(p, twoRows) && 64 * twoRows.lanes * width <= 128 * 1024)
            return p.alignedRealOutput ? CubeTailPlan{tail, 16, width, 1, 1, false, 1} : twoRows;
    }
    CubeTailPlan best;
    int bestWork = 0, bestCalls = 0;
    for (int rows : {1, 2}) {
        // The first multirow form combines two 16-lane prefixes into one full tile.
        if (rows == 2 && (pairedC2R || prefix != 16 || p.rows < 8))
            continue;
        for (int j : {32, 16, 8}) {
            // Odd prefixes end in a partial group. Pack zero-fills unused lanes
            // and Restore writes only the valid lanes.
            if ((rows == 2 && j != 32) || (blocked && n % 2 == 0 && !partial && (rows * prefix) % j != 0))
                continue;
            for (int tile : {64, 48, 32, 16}) {
                if ((blocked && tile == 16) || (!blocked && tile > width))
                    continue;
                const int kb = (half + tile - 1) / tile, nb = (half + tile) / tile;
                // With one output block the non-pipelined kernel only writes return slot 0.
                // UseRealCubePipeline independently checks both slots plus the saved origins.
                const int unused = pairedC2R && nb == 1 ? 16 * j * tile : 0;
                if (RealCubeUbBytes(n, rows, j, tile) - unused > 212 * 1024 || 64 * j * kb * tile > 128 * 1024)
                    continue;
                const int groups = (rows * prefix + j - 1) / j;
                const int work = groups * j * kb * nb * tile * tile, calls = groups * kb * nb;
                // Compare work and handshakes per real row, not per combined tile.
                const int scaledWork = work * best.rowsPerAivTile, scaledBestWork = bestWork * rows;
                const int scaledCalls = calls * best.rowsPerAivTile, scaledBestCalls = bestCalls * rows;
                // A complete pair of cosine and sine matrices stays in L0B.
                const bool preferWhole = !blocked;
                const bool whole = preferWhole && kb == 1 && nb == 1;
                const bool bestWhole = preferWhole && best.kBlocks == 1 && best.outBlocks == 1;
                if (!best.tail || (whole && !bestWhole) ||
                    (whole == bestWhole && (scaledWork < scaledBestWork ||
                                            (scaledWork == scaledBestWork &&
                                             (scaledCalls < scaledBestCalls ||
                                              (scaledCalls == scaledBestCalls && rows > best.rowsPerAivTile)))))) {
                    best = {tail, j, tile, kb, nb, false, rows};
                    bestWork = work;
                    bestCalls = calls;
                }
            }
        }
    }
    return best;
}
inline bool PreferRealCubeFactor(int tail, int prefix, int largest)
{
    if (tail >= 129)
        return tail == largest || (prefix <= 32 && largest >= 43);
    if (tail == largest)
        return tail >= (prefix <= 16 ? 29 : 47);
    return prefix <= 32 ? tail >= 55 && largest >= 11 : tail >= 85 && largest >= 17;
}
inline CubeTailPlan ShortRealCubeLayout(const FftMixedCommon& p, int size, int largest)
{
    // Keep the inexpensive prefix on Vec. Use the existing prime-tail threshold.
    const int prefix = size / largest;
    if (!PreferRealCubeFactor(largest, prefix, largest))
        return {};
    const auto base = PlanRealCubeLayout(p, largest);
    if (!base.tail || !p.allowRealCubePipeline)
        return base;
    // Cover a complete 32-byte output group with the narrowest single-panel layout.
    // Both AIVs execute the same tile count even when the final group is partial.
    const int group = p.n % 2 ? 8 : 4;
    for (int rows = group; rows > 1; rows /= 2) {
        if (p.rows <= rows / 2)
            continue;
        for (int lanes : {8, 16, 32}) {
            if (rows * prefix > lanes || 64 * lanes * base.kBlocks * base.width > 128 * 1024)
                continue;
            auto tile = base;
            tile.rowsPerAivTile = rows;
            tile.lanes = lanes;
            if (UseRealCubePipeline(p, tile))
                return tile;
        }
    }
    return base;
}
inline CubeTailPlan SelectRealCubeCandidate(const FftMixedCommon& p, int fixed = -1)
{
    const bool standaloneReal = !p.real2dAxis && !p.complex2dAxis;
    if (!p.cubeTailAllowed || !RealMixedLength(p.n, standaloneReal) || (p.real2dAxis && p.n % 2) ||
        !RealMixedRowsFit(p) || (p.pass != MixedCommonPass::Real && p.pass != MixedCommonPass::Hermitian) ||
        (!p.real2dAxis && (p.pass == MixedCommonPass::Real ? p.inverse : !p.inverse)))
        return {};
    if (fixed >= 0)
        return PlanRealCubeLayout(p, fixed);

    // Keep the hardest odd radix in the Cube tail. Try single-matrix sizes before blocked sizes.
    const int size = RealFftSize(int(p.n)), largest = LargestPrimeFactor(size);
    if (p.n < REAL_MIXED_MIN_LENGTH)
        return ShortRealCubeLayout(p, size, largest);
    for (int limit : {127, 255}) {
        const int lower = limit == 127 ? largest : 129;
        for (int tail = limit; tail >= lower; tail -= 2) {
            if (tail % largest || size % tail || !PreferRealCubeFactor(tail, size / tail, largest))
                continue;
            const auto layout = PlanRealCubeLayout(p, tail);
            if (layout.tail)
                return layout;
        }
    }
    return {};
}
inline CubeTailPlan SelectRealCubeTail(const FftMixedCommon& p)
{
    const bool planned = p.pass == MixedCommonPass::Hermitian && p.inverse && !p.complex2dAxis && !p.real2dAxis &&
                         p.hermitianTail >= 0;
    return SelectRealCubeCandidate(p, planned ? p.hermitianTail : FixedRealTargetTail(p));
}
// Keep the existing tail and weight tiling. Score the actual number of paired
// real groups, preserving the original cross-row pipeline when available.
inline CubeTailPlan PackedHermitianLayout(const FftMixedCommon& p, CubeTailPlan c)
{
    if (p.pass != MixedCommonPass::Hermitian || !p.inverse || p.real2dAxis || p.complex2dAxis || !p.cubeTailAllowed ||
        !(p.n & 1) || !c.tail || c.rowsPerAivTile != 1 || UseRealCubePipeline(p, c))
        return c;
    const int prefix = int(p.n) / c.tail;
    const int width = c.width;
    int groups = (prefix + 2 * c.lanes - 1) / (2 * c.lanes);
    for (int j : {32, 16, 8}) {
        const int next = (prefix + 2 * j - 1) / (2 * j);
        if (next > groups || next * j > groups * c.lanes || j == c.lanes)
            continue;
        const int unused = c.outBlocks == 1 ? 16 * j * width : 0;
        if (RealCubeUbBytes(int(p.n), 1, j, width) - unused > 212 * 1024 || 64 * j * c.kBlocks * width > 128 * 1024)
            continue;
        groups = next;
        c.lanes = j;
    }
    return c;
}
// The fused C2C kernel waits for the output acknowledgement before the next group.
// A single output block only uses slot zero. Each slot holds both trigonometric products.
inline int C2CResultFloats(const CubeTailPlan& cube) { return (cube.outBlocks == 1 ? 4 : 8) * cube.lanes * cube.width; }
inline CubeTailPlan TryResidentC2CTail(const CubeTailPlan& current, int prefix, int width, int rowFloats)
{
    // Keep existing single-block plans, including the lane count used for row splitting.
    if (current.outBlocks <= 1 || width > 64)
        return current;
    CubeTailPlan best = current;
    int bestRows = 0;
    for (int j : {32, 16, 8}) {
        const CubeTailPlan whole{current.tail, j, width, 1, 1, false};
        const int ub = 3 * rowFloats + 4 * j * width + C2CResultFloats(whole);
        if (ub > MIXED_ARENA_FLOATS || 64 * j * width > 128 * 1024)
            continue;
        // Ties retain the wider group, reducing cross-core handshakes.
        const int rows = (prefix + j - 1) / j * j;
        if (!bestRows || rows < bestRows) {
            best = whole;
            bestRows = rows;
        }
    }
    return best;
}
inline bool IndependentC2C(const FftMixedCommon& p)
{
    return p.pass == MixedCommonPass::Complex && p.cubeTailAllowed && !p.inverse && !p.complex2dAxis;
}

// Preview the same whole-row grouping in the tail selector and the final tiler.
// Widening only affects whole rows and never changes the split plan.
inline CubeTailPlan ChooseWholeLanes(const FftMixedCommon& p, CubeTailPlan cube)
{
    if (!IndependentC2C(p) || !cube.tail || cube.direct || cube.kBlocks != 1 || cube.outBlocks != 1)
        return cube;
    const int prefix = int(p.n) / cube.tail;
    const int groups = (prefix + cube.lanes - 1) / cube.lanes;
    const int padded = groups * cube.lanes;
    const int rowFloats = (2 * int(p.n) + 511) / 512 * 512;
    for (int lanes : {32, 16}) {
        if (lanes <= cube.lanes)
            break;
        const int count = (prefix + lanes - 1) / lanes;
        // Bound extra matrix work to one eighth of the original padded work.
        if (count >= groups || 8 * count * lanes > 9 * padded)
            continue;
        auto candidate = cube;
        candidate.lanes = lanes;
        const int ub = 3 * rowFloats + 4 * lanes * cube.width + C2CResultFloats(candidate);
        if (ub <= MIXED_ARENA_FLOATS && 64 * lanes * cube.width <= 128 * 1024)
            return candidate;
    }
    return cube;
}

inline bool HasFullC2CRowWaves(const FftMixedCommon& p)
{
    const int wave = C2C_FUSED_MAX_BLOCKS * C2CCompactRowGroup(p.n);
    return p.rows >= 4 * C2C_FUSED_MAX_BLOCKS && p.rows % wave == 0;
}
inline int PairedOddC2CTail(const FftMixedCommon& p);
inline bool PreferWholeC2CVec(const FftMixedCommon& p, const CubeTailPlan& cube);
inline CubeTailPlan LayoutC2CTail(const FftMixedCommon& p, int tail)
{
    const int n = int(p.n);
    const bool blocked = tail >= 129;
    const int prefix = n / tail, half = tail / 2;
    const int width = (half / 16 + 1) * 16;
    if (!blocked && prefix == 32)
        return {tail, 32, width, 1, 1, true};
    const bool forward1d = !p.inverse && !p.complex2dAxis;
    // The smallest group is eight lanes. Pack clears excess lanes and Restore
    // ignores them. Preserve the original grouping whenever an exact fit exists.
    const bool partial = forward1d && prefix % 8 != 0;
    const int rowFloats = (2 * n + 511) / 512 * 512;
    CubeTailPlan best;
    int bestWork = 0, bestCalls = 0;
    for (int j : {32, 16, 8}) {
        if (blocked && prefix % j != 0 && !partial)
            continue;
        for (int tile : {64, 48, 32, 16}) {
            if ((blocked && tile == 16) || (!blocked && tile > width))
                continue;
            const int kb = (half + tile - 1) / tile, nb = (half + tile) / tile;
            // UB holds three rows and six half-matrix fragments. L1 holds two input slots
            // for both AIVs and both (cosine/sine) stages. Weights use a separate L1 region.
            if (12 * rowFloats + 48 * j * tile > 212 * 1024 || 64 * j * kb * tile > 128 * 1024)
                continue;
            const int groups = (prefix + j - 1) / j;
            const int work = groups * j * kb * nb * tile * tile;
            const int calls = groups * kb * nb;
            if (!best.tail || work < bestWork || (work == bestWork && calls < bestCalls)) {
                best = {tail, j, tile, kb, nb, false};
                bestWork = work;
                bestCalls = calls;
            }
        }
    }
    if (!forward1d || blocked)
        return best;
    return TryResidentC2CTail(best, prefix, width, rowFloats);
}
inline CubeTailPlan ConsiderCompositeSwap(const FftMixedCommon& p, const CubeTailPlan& incumbent);
inline CubeTailPlan BeforeCompositeSwap(const FftMixedCommon& p)
{
    if (p.pass != MixedCommonPass::Complex)
        return PackedHermitianLayout(p, SelectRealCubeTail(p));
    if (!p.cubeTailAllowed || !ComplexMixedAxisFits(p))
        return {};
    const int n = static_cast<int>(p.n);
    const int original = CubeTailFactorForLength(n);
    const int tail = original ? original : PairedOddC2CTail(p);
    auto best = tail ? LayoutC2CTail(p, tail) : CubeTailPlan{};
    if (!original && (best.kBlocks != 2 || best.outBlocks != 2))
        best = {};
    if (original && original < 129 && !best.direct && IndependentC2C(p) && PreferWholeC2CVec(p, best))
        best = {};
    return best;
}
inline CubeTailPlan SelectCubeTail(const FftMixedCommon& p)
{
    const auto best = BeforeCompositeSwap(p);
    if (!IndependentC2C(p) || !ComplexMixedAxisFits(p))
        return best;
    return ConsiderCompositeSwap(p, best);
}
inline bool UseMixedCubeTail(const FftMixedCommon& p) { return SelectCubeTail(p).tail != 0; }
inline int CubeWeightOffset(int n) { return (2 * n + 7) / 8 * 8; }
inline bool ValidMixedCommon(const FftMixedCommon& p)
{
    if (p.real2dAxis) {
        // Odd rows expand in UB to N complex points; even rows use the packed N/2 transform.
        return (p.pass == MixedCommonPass::Real || p.pass == MixedCommonPass::Hermitian) && p.n >= 16 && p.n <= 8192 &&
               p.rows >= 1 && p.rows <= 0x7fffffff / (2 * p.n) && LargestPrimeFactor(static_cast<int>(p.n)) <= 251;
    }
    if (p.complex2dAxis || p.pass == MixedCommonPass::Complex) {
        if (p.pass != MixedCommonPass::Complex || !ComplexMixedAxisFits(p) || p.rows < 1 ||
            p.rows > INT32_MAX / (2 * p.n))
            return false;
        if (p.complex2dAxis)
            return LargestPrimeFactor(static_cast<int>(p.n)) <= 251;
        // Below the first RegBase size the existing Vec prefix is the complete FFT.
        const bool regBase = p.n >= 32 && (p.n & (p.n - 1)) == 0;
        return !regBase && (p.cubeTailAllowed || (p.n % 32 == 0 && p.rows <= 8192));
    }
    const bool lengthOk = p.cubeTailAllowed ? RealMixedLength(p.n, true) : MixedCommonLength(p.n);
    return lengthOk && RealMixedRowsFit(p) &&
           ((p.pass == MixedCommonPass::Real && !p.inverse) || (p.pass == MixedCommonPass::Hermitian && p.inverse));
}
// Keep every eligible mixed pass on the capacity-based scheduler, including
// one-row tiles. Two data regions remain when three no longer fit a full row.
struct MixedCommonTilePlan {
    int key, buffers, capacity, rows;
};
inline MixedCommonTilePlan SelectMixedCommonTile(const FftMixedCommon& p)
{
    if (!ValidMixedCommon(p))
        return {-1, 0, 0, 0};
    const bool real = p.pass != MixedCommonPass::Complex && p.n % 2 == 0;
    const int stride = static_cast<int>(MixedRowStride(real ? p.n : 2 * p.n));
    int buffers;
    if (real)
        buffers = p.n > 5312 && p.n <= 6688 ? 3 : 4;
    else if (p.n <= 2944)
        buffers = 4;
    else
        buffers = ((MIXED_ARENA_FLOATS - 2 * p.n) / 3 / 8) * 8 >= stride ? 3 : 2;
    const int capacity = ((MIXED_ARENA_FLOATS - 2 * p.n) / buffers / 8) * 8;
    const int rows = capacity / stride;
    if (rows == 0)
        return {-1, 0, 0, 0};
    const int key = real ? (buffers == 3 ? 25 : 21) : buffers == 4 ? 19 : buffers == 3 ? 22 : 26;
    return {key, buffers, capacity, rows};
}
// Compare the padded link traffic per row, in units of a 16-byte panel element.
inline int C2CPanelUnits(int n, const CubeTailPlan& c)
{
    const int groups = (n / c.tail + c.lanes - 1) / c.lanes;
    return groups * c.lanes * c.width * (c.kBlocks + c.outBlocks);
}

// Compare only whole rows. The incumbent has already applied the Vec and paired-tail rules.
inline CubeTailPlan ConsiderCompositeSwap(const FftMixedCommon& p, const CubeTailPlan& incumbent)
{
    // The initial route determines row alignment. Re-tiling with the final alignment must choose the same Q.
    const int n = int(p.n);
    if (!IndependentC2C(p) || !HasFullC2CRowWaves(p) || (n % 11 && n % 13) || incumbent.direct)
        return incumbent;
    int common = 0, oldPanels = 0;
    if (incumbent.tail) {
        common = LargestPrimeFactor(incumbent.tail);
        const int a = incumbent.tail / common;
        if ((a != 3 && a != 5 && a != 7) || incumbent.kBlocks != 1 || incumbent.outBlocks != 1)
            return incumbent;
        oldPanels = C2CPanelUnits(n, ChooseWholeLanes(p, incumbent));
    } else if (SelectMixedCommonTile(p).rows != 1) {
        return incumbent;
    }

    auto best = incumbent;
    std::tuple<int, int, int, int, int> bestScore{};
    bool found = false;
    // These are all prime pairs with 11 <= a <= b and 129 <= a*b <= 255.
    for (int a : {11, 13}) {
        if (n % a)
            continue;
        for (int b : {13, 17, 19, 23}) {
            const int q = a * b;
            if (q > 255 || n % q || (common && common != b))
                continue;
            const int prefix = n / q;
            if (prefix < 8 || !(prefix & (prefix - 1)))
                continue;
            const auto c = LayoutC2CTail(p, q);
            // Two K panels, two output panels, one row. The planner already checks L1 inputs.
            if (c.kBlocks != 2 || c.outBlocks != 2 || (c.lanes != 8 && c.lanes != 16) ||
                32 * c.lanes * c.kBlocks * c.width > 64 * 1024 || 4 * c.kBlocks * c.width * c.width > 32 * 1024)
                continue;
            const int groups = (prefix + c.lanes - 1) / c.lanes;
            const int padded = groups * c.lanes;
            const int panels = C2CPanelUnits(n, c);
            if (common ? panels >= oldPanels : 8 * padded > 9 * prefix)
                continue;
            // A swap always replaces a small radix in the tail by 11 or 13, reducing Vec work.
            // For a fixed N, minimize remaining work by maximizing the two removed terms.
            const int saved = (n / a) * (a / 2) * (a / 2) + (n / b) * (b / 2) * (b / 2);
            const int pairs = groups * c.kBlocks * c.outBlocks;
            const int mac = 4 * pairs * c.lanes * c.width * c.width;
            const auto score = std::make_tuple(panels, pairs, -saved, mac, q);
            if (!found || score < bestScore) {
                best = c;
                bestScore = score;
                found = true;
            }
        }
    }
    return best;
}

// Consider replacing two odd Vec stages when the power-of-two prefix fills
// complete Cube groups. The existing blocked planner checks J, UB and L1.
inline int PairedOddC2CTail(const FftMixedCommon& p)
{
    if (!IndependentC2C(p) || !HasFullC2CRowWaves(p) || p.n % 8)
        return 0;
    const int n = int(p.n);
    const int odd = n / (n & -n);
    if (odd < 129 || odd > 255)
        return 0;
    const int largest = LargestPrimeFactor(odd);
    const int smaller = odd / largest;
    if (smaller != 11 && smaller != 13)
        return 0;
    // Retain multirow Vec when both odd radices are small.
    return largest >= 17 || SelectMixedCommonTile(p).rows == 1 ? odd : 0;
}
// Only for standalone forward C2C. Direct and blocked tails have already returned.
inline bool PreferWholeC2CVec(const FftMixedCommon& p, const CubeTailPlan& cube)
{
    // V5 and V17 avoid repeated narrow groups. V17 pairs all nonzero
    // frequencies, and three or four row buffers support prefetch.
    if (cube.tail == 5 * 17 && HasFullC2CRowWaves(p)) {
        const auto whole = ChooseWholeLanes(p, cube);
        return whole.kBlocks == 1 && whole.outBlocks == 1 && whole.lanes == 8 && p.n > 2 * whole.tail * whole.lanes &&
               SelectMixedCommonTile(p).buffers >= 3;
    }
    // A short 3 x prime tail can use two Vec stages instead of repeated Cube groups.
    const int prime = cube.tail / 3;
    if (cube.tail % 3 || prime < 17 || prime > 23 || p.rows < 2 * C2C_FUSED_MAX_BLOCKS)
        return false;
    // Require balanced complete row groups and enough UB for a multirow Vec tile.
    const int wave = C2C_FUSED_MAX_BLOCKS * C2CCompactRowGroup(p.n);
    if (p.rows % wave || LargestPrimeFactor(prime) != prime || SelectMixedCommonTile(p).rows < 2)
        return false;

    const auto whole = ChooseWholeLanes(p, cube);
    if (p.n <= 2 * whole.tail * whole.lanes)
        return false;
    // BatchedOddStage pairs nonzero frequencies. An odd half leaves one extra
    // frequency. Favor wide Cube groups if even two rows of it exceed a SIMT block.
    constexpr int simtThreads = 256;
    const bool extraFrequency = (prime / 2) % 2 != 0;
    const bool needsMoreThreads = 2 * (p.n / prime) > simtThreads;
    return !(whole.lanes >= 16 && extraFrequency && needsMoreThreads);
}
inline int64_t MixedCommonFloats(const FftMixedCommon& p, bool output)
{
    if (p.pass == MixedCommonPass::Real)
        return p.rows * (output ? 2 * (p.n / 2 + 1) : p.n);
    if (p.pass == MixedCommonPass::Hermitian)
        return p.rows * (output ? p.n : 2 * (p.n / 2 + 1));
    return 2 * p.rows * p.n;
}
inline int64_t MixedCommonCoeffFloats(const FftMixedCommon& p)
{
    const auto plan = SelectCubeTail(p);
    if (!plan.tail)
        return 2 * p.n;
    return CubeWeightOffset(p.n) + 2 * plan.width * plan.width * plan.kBlocks * plan.outBlocks;
}
inline int64_t MixedCommonStorageFloats(const FftMixedCommon& p, bool output)
{
    if (output && p.pass == MixedCommonPass::Hermitian && p.alignedRealOutput && !p.phasedRealOutput)
        return p.rows * ((p.n + 7) / 8 * 8);
    return p.pass == MixedCommonPass::Complex && p.alignedComplexRows ? p.rows * C2CAlignedRowFloats(p.n) :
                                                                        MixedCommonFloats(p, output);
}
struct MixedCommonTiling {
    int32_t n, rows, pass, inverse, radix2Stages, oddStages, twoFrequencies, rowGroup;
    int32_t radix[8], prev[8];
    int32_t tail, kBlocks, outBlocks, rowsPerAivTile, realCubePipeline;
    int32_t complexRowStride;
};
inline bool BuildMixedCommonTiling(const FftMixedCommon& p, MixedCommonTiling& t)
{
    t = {};
    t.rowsPerAivTile = 1;
    if (!ValidMixedCommon(p))
        return false;
    t.n = int32_t(p.n);
    t.rows = int32_t(p.rows);
    // Assign complete 32-byte GM blocks to one core even for short/odd rows.
    t.rowGroup = (p.complex2dAxis || p.cubeTailAllowed) ? C2CCompactRowGroup(p.n) : 1;
    if (p.pass == MixedCommonPass::Complex) {
        t.complexRowStride = int32_t(p.alignedComplexRows ? C2CAlignedRowFloats(p.n) : 2 * p.n);
        if (p.alignedComplexRows)
            t.rowGroup = 1;
    }
    t.pass = int32_t(p.pass);
    t.inverse = p.inverse;
    // Use paired symmetric outputs for larger transforms.
    t.twoFrequencies = p.n >= 1824;
    int left = p.pass == MixedCommonPass::Complex || t.n % 2 ? t.n : t.n / 2, prev = 1;
    const auto cube = SelectCubeTail(p);
    t.rowsPerAivTile = cube.rowsPerAivTile;
    t.realCubePipeline = UseRealCubePipeline(p, cube);
    if (p.pass != MixedCommonPass::Complex && t.n % 2) {
        // Eight odd-length real output rows always end at a complete 32-byte block.
        t.rowGroup = 8;
    } else if (cube.tail && p.pass != MixedCommonPass::Complex) {
        t.rowGroup = 4;
    } else if (p.pass != MixedCommonPass::Complex && p.cubeTailAllowed && FixedRealTargetTail(p) < 0) {
        // Adjacent AIVs must not write parts of the same 32-byte GM block.
        const int outputFloats = p.pass == MixedCommonPass::Real ? t.n + 2 : t.n;
        t.rowGroup = outputFloats % 8 == 0 ? 1 : outputFloats % 4 == 0 ? 2 : 4;
    }
    if (p.alignedRealOutput && p.pass == MixedCommonPass::Hermitian) {
        t.rowGroup = 1;
        t.rowsPerAivTile = 1;
        // A compact, unaligned real pitch signals the two-phase store to the Cube kernel.
        t.complexRowStride = p.phasedRealOutput ? t.n : (t.n + 7) / 8 * 8;
    }
    t.tail = cube.tail;
    t.kBlocks = cube.kBlocks;
    t.outBlocks = cube.outBlocks;
    if (cube.tail)
        left /= cube.tail;
    while (left % 2 == 0) {
        ++t.radix2Stages;
        left /= 2;
        prev *= 2;
    }
    for (int divisor = 3; left > 1; divisor += 2) {
        // With smaller factors removed, the remaining length is prime once divisor exceeds its square root.
        const int r = divisor * divisor > left ? left : divisor;
        while (left % r == 0) {
            if (t.oddStages == 8)
                return false;
            t.radix[t.oddStages] = r;
            t.prev[t.oddStages++] = prev;
            left /= r;
            prev *= r;
        }
    }
    // In a swapped tail the first radix-7 pass can skip its twiddle loads.
    // Never disturb a power-of-two prefix or a pre-existing blocked tail.
    if (IndependentC2C(p) && HasFullC2CRowWaves(p) && cube.tail >= 129 && !t.radix2Stages && t.oddStages == 2 &&
        t.radix[0] < 7 && t.radix[1] == 7) {
        const int oldQ = BeforeCompositeSwap(p).tail;
        if (oldQ && oldQ != cube.tail) {
            const int first = t.radix[0];
            t.radix[0] = t.radix[1];
            t.radix[1] = first;
            t.prev[1] = t.prev[0] * t.radix[0];
        }
    }
    // ValidMixedCommon already selected the route. N=1 has no stages and copies the input tile.
    return true;
}
} // namespace AsdSip::OpParam
