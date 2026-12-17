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
#include "fft_c2r_split.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace c2r_split {
inline bool CanPairSplitCube(const AsdSip::OpParam::CubeTailPlan& c, int64_t rows, int aiv, int aic)
{
    if (!c.tail || c.direct || aic < 1 || rows < 1 || rows > aiv / 2)
        return false;
    const bool single = c.kBlocks == 1 && c.outBlocks == 1;
    // The split kernel consumes groups of eight even when the whole row uses a
    // larger J. K and output blocking determine the shared weight layout.
    const bool supported = c.width == 16 || c.width == 32 || c.width == 48 || c.width == 64;
    return supported && (single || (c.kBlocks == 2 && c.outBlocks == 2)) &&
           64 * LANES * c.kBlocks * c.width <= 128 * 1024;
}
inline bool WiderHermitianSplit(const AsdSip::OpParam::CubeTailPlan& c)
{
    return c.tail && (c.lanes != LANES || c.width == 64);
}

// Every AIV, including a dummy partner, must reach the same number of barriers.
// Consecutive waves can run independently only at a 32-byte output boundary.
inline bool CanPhaseHermitianRows(int64_t n, int64_t rows, int aiv, int aic)
{
    if (rows < 2 || n < 8 || n % 8 == 0)
        return false;
    const int blocks = AsdSip::OpParam::C2CRowBlockCount(rows, true, aiv, aic);
    const int64_t pairs = (rows + 1) / 2;
    return blocks > 0 && pairs % blocks == 0 && (pairs == blocks || (2 * blocks * n) % 8 == 0);
}
inline bool PreferAlignedCubeRows(int64_t batch, int rowGroup, int aiv, int aic)
{
    return batch > 1 && rowGroup > 1 && !AsdSip::OpParam::C2CCompactRowsBalanced(batch, rowGroup, true, aiv, aic);
}

// Compare short T48 rows to the cost of launching the split prefix and tail.
// Scores are in equivalent FP32 output elements, calibrated on 950DT.
inline bool ShortWideSplitPaysOff(int64_t n, int64_t batch, int p, int q, int aiv)
{
    if (p == 1)
        return false;
    constexpr int tile = AsdSip::OpParam::C2C_LAYOUT_TILE_FLOATS;
    constexpr int prefixWeight = 6;
    constexpr int minimumSaving = 4608;
    const int64_t elements = n * batch;
    const int64_t wave = int64_t(aiv) * tile;
    const int64_t compactPeak = elements / wave * tile + std::min<int64_t>(elements % wave, tile);
    const int64_t outputBlocks = (elements + 7) / 8;
    const int64_t splitOutputPeak = 8 * ((outputBlocks + aiv - 1) / aiv);
    const int shards = std::min({MAX_AIV_PER_ROW, int(aiv / batch), q});
    const int maxColumns = (q + shards - 1) / shards;
    const int prefixWorkSaved = (p - 1) * (q - maxColumns);
    return compactPeak - splitOutputPeak + prefixWeight * prefixWorkSaved >= minimumSaving;
}

inline bool PreferHermitianCubeSplit(const AsdSip::OpParam::FftMixedCommon& fft, int p,
                                     const AsdSip::OpParam::CubeTailPlan& cube, int rowGroup, int aiv, int aic)
{
    // Keep cheap or short prefixes fused when opening up the larger tiles.
    if (WiderHermitianSplit(cube))
        return p > 4 * LANES && AsdSip::OpParam::LargestPrimeFactor(p) >= 11;
    if (p <= LANES) {
        // One Cube task per row in both layouts. A phased whole store no longer needs compaction.
        if (PreferAlignedCubeRows(fft.rows, rowGroup, aiv, aic) && CanPhaseHermitianRows(fft.n, fft.rows, aiv, aic))
            return false;
        // One Cube task per row. A single weight tile can use the paired
        // split path when whole rows require a separate compaction kernel.
        return cube.kBlocks == 1 && cube.outBlocks == 1 && fft.n % 8 != 0 &&
               PreferAlignedCubeRows(fft.rows, rowGroup, aiv, aic) &&
               (cube.width < 48 || ShortWideSplitPaysOff(fft.n, fft.rows, p, cube.tail, aiv));
    }
    // A short binary prefix with at most one V3 has little work to spread.
    // Keep whole rows when existing rows already occupy an eighth of the AIVs.
    const int odd = p / (p & -p);
    return p > 4 * LANES || odd > 3 || fft.rows * 8 < aiv;
}

inline int PairedCubeBlocks(const Plan& s, int aiv, int aic)
{
    return std::min({aic, aiv / 2, s.batch * ((s.shards + 1) / 2), (s.batch * s.groups + 1) / 2});
}

inline bool PreferHermitianWholeRows(const AsdSip::OpParam::FftMixedCommon& fft, int lanes)
{
    using namespace AsdSip::OpParam;
    MixedCommonTiling t{};
    return fft.pass == MixedCommonPass::Hermitian && fft.inverse && fft.cubeTailAllowed && !fft.real2dAxis &&
           !fft.complex2dAxis && !SelectCubeTail(fft).tail && lanes > 0 && fft.rows >= lanes &&
           BuildMixedCommonTiling(fft, t) && (fft.rows - 1) / t.rowGroup + 1 < lanes;
}
// Each prefix task owns a distinct range of Q columns of one Hermitian row.
// Intermediate rows have eight complex lanes, so even adjacent producers
// never share a destination cache line. Final writes own 32-byte blocks.
inline bool BuildHermitianSplitGeometry(Plan& out, const AsdSip::OpParam::FftMixedCommon& fft,
                                        const AsdSip::OpParam::CubeTailPlan& c, int aiv, int aic)
{
    using namespace AsdSip::OpParam;
    if (fft.pass != MixedCommonPass::Hermitian || !fft.inverse || fft.real2dAxis || fft.complex2dAxis ||
        !fft.cubeTailAllowed || aiv < 2 || (c.tail && !CanPairSplitCube(c, fft.rows, aiv, aic)))
        return false;
    // One complete 32-byte output block per AIV avoids per-scalar staging.
    // Short transforms keep their fused row kernel.
    if (!c.tail && fft.rows * fft.n < int64_t(aiv) * 8)
        return false;
    Plan s{};
    if (!BuildMixedCommonTiling(fft, s.prefix))
        return false;
    const int lanes = c.tail ? 2 * std::min(aic, aiv / 2) : aiv;
    const int liveRows = int((fft.rows - 1) / s.prefix.rowGroup + 1);
    if (liveRows >= lanes)
        return false;
    s.n = int(fft.n);
    s.batch = int(fft.rows);
    if (!c.tail && !s.prefix.oddStages)
        return false;
    s.q = c.tail ? c.tail : s.prefix.radix[--s.prefix.oddStages];
    s.p = RealFftSize(s.n) / s.q;
    if (c.tail && !PreferHermitianCubeSplit(fft, s.p, c, s.prefix.rowGroup, aiv, aic))
        return false;
    s.groups = (s.p + LANES - 1) / LANES;
    // Odd inverse rows are conjugate across Q after the crossing twiddle.
    // Only the intermediate spectrum is short. The Cube still produces all Q columns.
    const int columns = c.tail && s.n % 2 ? s.q / 2 + 1 : s.q;
    const int shardLimit = WiderHermitianSplit(c) ? aiv : MAX_AIV_PER_ROW;
    s.shards = c.tail ? std::min({shardLimit, aiv / s.batch, columns}) : std::min(s.q, (aiv + s.batch - 1) / s.batch);
    const int maxShards = c.tail ? s.shards : s.q;
    const int originalRoots = int(C2CAlignedRowFloats(s.n));
    // Increase the partition count if a whole prefix shard would exceed UB.
    for (; s.shards <= maxShards; ++s.shards) {
        s.span = (columns + s.shards - 1) / s.shards;
        s.prefix.n = s.p * s.span;
        s.arenaStride = int(C2CAlignedRowFloats(s.span * s.groups * LANES));
        if (originalRoots + C2CAlignedRowFloats(s.prefix.n) + 2 * s.arenaStride <= MIXED_ARENA_FLOATS)
            break;
    }
    if (s.shards > maxShards || s.batch * s.shards <= liveRows)
        return false;
    s.prefix.tail = s.prefix.pass = 0;
    s.prefix.rows = s.prefix.rowGroup = 1;
    s.prefixBlocks = std::min(aiv, s.batch * s.shards);
    s.cube.n = LANES * s.q;
    s.cube.rows = s.batch * s.groups;
    s.cube.tail = s.q;
    s.cube.complexRowStride = 2 * LANES * columns;
    s.cube.rowGroup = s.cube.rowsPerAivTile = 1;
    s.cube.kBlocks = c.kBlocks;
    s.cube.outBlocks = c.outBlocks;
    s.width = c.tail ? c.width : 0;
    s.cubeBlocks = c.tail ? PairedCubeBlocks(s, aiv, aic) : 0;
    const int total = s.n * s.batch;
    // An even C2R row is Q strips of P interleaved complex results.
    // A four-complex boundary gives every producer a whole 32-byte store,
    // including a partial last LANES group. Zero skips the compact launch.
    const bool directOutput = c.tail && s.n % 2 == 0 && s.p % 4 == 0;
    s.outputBlocks = directOutput ? 0 : std::min(aiv, (total + 7) / 8);
    s.workspaceFloats = int64_t(s.cube.rows) * s.cube.complexRowStride;
    out = s;
    return true;
}

// Exchange only the final small Vec radix. Preserve the earlier stages,
// resident weights, lane count, group count, pipeline and whole-row layout.
inline void PlanHermitianTail(AsdSip::OpParam::FftMixedCommon& fft, int aiv, int aic)
{
    using namespace AsdSip::OpParam;
    if (fft.pass != MixedCommonPass::Hermitian || !fft.inverse || fft.complex2dAxis || fft.real2dAxis ||
        !fft.cubeTailAllowed || FixedRealTargetTail(fft) >= 0 || aiv < 2 || aic < 1)
        return;
    const auto raw = SelectRealCubeTail(fft);
    if (!raw.tail || raw.tail > 127 || raw.kBlocks != 1 || raw.outBlocks != 1)
        return;
    const int length = RealFftSize(int(fft.n));
    const int p = length / raw.tail;
    const int last = LargestPrimeFactor(p);
    // Retain a first-stage V3. No substitution may introduce a general odd radix.
    if ((last != 3 && last != 5) || (last == 3 && p == 3))
        return;
    const int largest = LargestPrimeFactor(raw.tail);
    for (int next : {5, 7}) {
        if (next <= last || raw.tail % next || next >= largest)
            continue;
        const int q = raw.tail / next * last;
        const int prefix = length / q;
        if (!PreferRealCubeFactor(q, prefix, largest))
            continue;
        auto trial = fft;
        trial.hermitianTail = q;
        const auto other = SelectRealCubeTail(trial);
        if (!other.tail || other.kBlocks != 1 || other.outBlocks != 1 || other.width >= raw.width)
            continue;
        const auto a = PackedHermitianLayout(fft, raw);
        const auto b = PackedHermitianLayout(trial, other);
        const bool pipe = UseRealCubePipeline(fft, a);
        if (a.rowsPerAivTile != 1 || b.rowsPerAivTile != 1 || a.lanes != b.lanes ||
            pipe != UseRealCubePipeline(trial, b))
            continue;
        const int span = (fft.n % 2 && !pipe) ? 2 * a.lanes : a.lanes;
        if ((p - 1) / span != (prefix - 1) / span)
            continue;
        Plan split{};
        if (BuildHermitianSplitGeometry(split, fft, raw, aiv, aic) ||
            BuildHermitianSplitGeometry(split, trial, other, aiv, aic))
            continue;
        fft.hermitianTail = q;
        return;
    }
}

inline bool PrepareHermitian(Plan& out, const AsdSip::OpParam::FftMixedCommon& fft,
                             const AsdSip::OpParam::CubeTailPlan& c, int aiv, int aic, std::vector<float>& tw)
{
    using namespace AsdSip::OpParam;
    Plan s{};
    if (!BuildHermitianSplitGeometry(s, fft, c, aiv, aic))
        return false;
    s.prefixRoots = int(tw.size());
    s.cubeRoots = s.prefixRoots + int(C2CAlignedRowFloats(s.prefix.n));
    s.cubeWeights = c.tail ? CubeWeightOffset(s.n) : 0;
    tw.resize(s.cubeRoots + (c.tail ? 0 : 2 * s.q));
    for (int k = 0; k < s.prefix.n; ++k) {
        const double angle = 6.28318530717958647692 * k / s.prefix.n;
        tw[s.prefixRoots + 2 * k] = float(std::cos(angle));
        tw[s.prefixRoots + 2 * k + 1] = float(std::sin(angle));
    }
    if (!c.tail) {
        for (int k = 0; k < s.q; ++k) {
            const int w = 2 * k * (s.n / s.q);
            tw[s.cubeRoots + 2 * k] = tw[w];
            tw[s.cubeRoots + 2 * k + 1] = tw[w + 1];
        }
    }
    out = s;
    return true;
}

inline VecTailSchedule PlanVecTail(const Plan& s)
{
    if (!s.shards || s.width || s.outputBlocks <= 0 || s.q <= 1 || !(s.q % 2) ||
        2LL * LANES * s.groups * s.q > CACHED_ROW_FLOATS)
        return {};
    if (s.n % 2)
        return {1, true};

    // Keep the packed-even rule, including its busiest-block limit.
    const int units = (s.n * s.batch + 7) / 8;
    const int pairs = 4 * ((units + s.outputBlocks - 1) / s.outputBlocks);
    const int q = s.q;
    int parts = 1;
    while (parts < 16 && 2 * parts * pairs <= 256 && 2 * parts * parts <= q)
        parts *= 2;
    return {q - (q + parts - 1) / parts - parts >= 32 ? parts : 1, false};
}

inline int64_t SplitWorkspaceFloats(const Plan& s)
{
    if (!s.width || !s.outputBlocks)
        return s.workspaceFloats;
    // Odd C2R stores only the real component in the second buffer.
    const bool realOnly = s.n % 2;
    return s.workspaceFloats + (realOnly ? int64_t(s.cube.rows) * s.cube.n : s.workspaceFloats);
}

inline void ScheduleHermitian(Plan& split, AsdSip::OpParam::FftMixedCommon& fft, const AsdSip::OpParam::CubeTailPlan& c,
                              int aiv, int aic, std::vector<float>& tw)
{
    using namespace AsdSip::OpParam;
    if (!c.tail) {
        fft.alignedRealOutput = PreferHermitianWholeRows(fft, aiv);
        // Equal contiguous assignments allow one common barrier between the two sets of DMA writes.
        fft.phasedRealOutput = fft.alignedRealOutput && (fft.n & 1) && fft.n >= 8 && fft.rows % aiv == 0;
        if (!fft.alignedRealOutput)
            PrepareHermitian(split, fft, c, aiv, aic, tw);
    } else {
        // Split tasks still own eight positions each. Keep their original eligibility.
        const auto splitCube = (fft.n & 1) ? SelectRealCubeTail(fft) : c;
        if (PrepareHermitian(split, fft, splitCube, aiv, aic, tw) || fft.rows <= 1)
            return;
        MixedCommonTiling compact{};
        fft.alignedRealOutput = BuildMixedCommonTiling(fft, compact) &&
                                PreferAlignedCubeRows(fft.rows, compact.rowGroup, aiv, aic);
        fft.phasedRealOutput = fft.alignedRealOutput && CanPhaseHermitianRows(fft.n, fft.rows, aiv, aic);
    }
}
} // namespace c2r_split
