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
#include "fft_c2c_split.h"
#include "fft_c2c_fixed_plan.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace row_split {
inline bool PreferWholeRows(const AsdSip::OpParam::FftMixedCommon& fft, const AsdSip::OpParam::CubeTailPlan& c, int aiv)
{
    const int p = int(fft.n / c.tail);
    const bool needsConversion = fft.alignedComplexRows && fft.n % 4 != 0;
    if (c.lanes != REFERENCE_LANES || c.width > 32) {
        // A compact row can finish in one launch. For at most four whole-row
        // groups, keep it fused if rows already occupy an eighth of the AIVs
        // or the matrix is only one 16-column tile wide.
        if (!needsConversion && p <= 4 * c.lanes && (fft.rows * 8 >= aiv || c.width == 16))
            return true;
        // Require five or more reference groups and a generic odd radix.
        return p <= 4 * REFERENCE_LANES || AsdSip::OpParam::LargestPrimeFactor(p) < 11;
    }
    // A padded whole-row path still needs pack/unpack. Do not apply the
    // single-launch shortcut unless the actual whole-row layout is compact.
    if (needsConversion)
        return false;
    if (p <= REFERENCE_LANES)
        return true;
    int odd = p;
    while (odd % 2 == 0)
        odd /= 2;
    // At most four tail groups, a short small-radix prefix, and enough rows
    // to occupy an eighth of the available AIVs. This is a conservative
    // structural heuristic, not a cycle estimate or a measured shape table.
    return p <= 4 * REFERENCE_LANES && odd <= 7 && fft.rows * 8 >= aiv;
}

inline void RemoveRedundantPrefixShards(Plan& s)
{
    // Keep the SAME worst-case columns, local FFT, roots, UB and tail plan.
    // Fewer shards only reduce repeated roots and padded prefix columns.
    int shards = (s.q + s.span - 1) / s.span;
    if (!s.tailAivs) {
        // Preserve the fixed tail's existing AIC count and hence its waves.
        const int pairsPerRow = (s.cubeBlocks + s.batch - 1) / s.batch;
        shards = std::max(shards, 2 * pairsPerRow - 1);
    }
    s.shards = std::max(2, std::min(s.shards, shards));
}

inline bool BuildDynamicPlan(Plan& out, const AsdSip::OpParam::FftMixedCommon& fft,
                             const AsdSip::OpParam::CubeTailPlan& c, int aiv, int aic)
{
    using namespace AsdSip::OpParam;
    if (fft.pass != MixedCommonPass::Complex || fft.inverse || fft.complex2dAxis || !SplitTailSupported(c) || aic < 1 ||
        fft.rows < 1 || fft.rows > aiv / 2)
        return false;
    Plan s{};
    s.n = int(fft.n);
    s.batch = int(fft.rows);
    s.p = s.n / c.tail;
    s.q = c.tail;
    s.shards = std::min(aiv / s.batch, s.q);
    s.span = (s.q + s.shards - 1) / s.shards;
    s.width = c.width;
    // Independent tail tasks, rather than prefix shards, determine tail parallelism.
    const int peers = 2 * std::min({aic, aiv / 2, MAX_TAIL_AIV / 2});
    s.tailAivs = std::min(peers, s.batch * s.p);
    if (s.tailAivs < s.batch || s.batch > MAX_TAIL_AIV)
        return false;
    s.cubeBlocks = (s.tailAivs + 1) / 2;
    // A write block holds four complex values. For a compact aligned
    // pitch, partition whole blocks so no two producers modify the same one.
    const int step = s.p % 4 == 0 ? 4 : 1;
    int first = 0, maxCount = 0;
    for (int row = 0; row < s.batch; ++row) {
        auto& r = s.tailRows[row];
        r.first = first;
        r.count = s.tailAivs / s.batch + (row < s.tailAivs % s.batch);
        r.base = s.p / step / r.count * step;
        r.remainder = s.p / step % r.count;
        s.groups = std::max(s.groups, r.count);
        for (int part = 0; part < r.count; ++part) {
            auto& v = s.tailParts[first++];
            v.begin = part * r.base + step * std::min(part, r.remainder);
            v.count = r.base + (part < r.remainder ? step : 0);
            maxCount = std::max(maxCount, v.count);
        }
    }
    // Four complex lanes give each Q row a whole 32-byte output block.
    // Actual counts can be 1, 2, 3, ...; this padding is not a task minimum.
    s.tailLanes = (maxCount + 3) / 4 * 4;
    s.tailXF = 2 * s.tailLanes * s.q;
    s.tailPacked = s.tailXF + 2 * s.tailLanes;
    s.tailFragment = 2 * s.tailLanes * s.width;
    s.tailResult = s.tailPacked + 2 * s.tailFragment;
    if (4 * s.tailLanes * s.width * 4 > 64 * 1024 || (s.tailResult + 2 * s.tailFragment) * 4 > 212 * 1024)
        return false;
    s.outputBlocks = std::min(aiv, (s.batch * s.n + OUTPUT_TILE - 1) / OUTPUT_TILE);
    if (s.shards < 2 || !BuildMixedCommonTiling(fft, s.prefix))
        return false;
    s.prefix.n = s.p * s.span;
    s.prefix.tail = 0;
    s.prefix.rows = 1;
    s.prefix.rowGroup = 1;
    s.arenaStride = int(C2CAlignedRowFloats(s.span * s.groups * s.tailLanes));
    // Full roots for the crossing twiddle, local FFT roots, two data buffers.
    if (C2CAlignedRowFloats(s.n) + C2CAlignedRowFloats(s.prefix.n) + 2 * s.arenaStride > MIXED_ARENA_FLOATS)
        return false;
    // Each tail AIV owns a separately padded GM tile. Adjacent FFT rows never
    // share a producer write block, including when their tail group sizes differ.
    s.cube.n = s.tailLanes * s.q;
    s.cube.tail = s.q;
    s.cube.rows = s.tailAivs;
    s.cube.complexRowStride = 2 * s.cube.n;
    s.cube.rowGroup = s.cube.rowsPerAivTile = s.cube.kBlocks = s.cube.outBlocks = 1;
    s.workspaceFloats = int64_t(s.cube.rows) * s.cube.complexRowStride;
    out = s;
    return true;
}

// Same-phase writes must not share a 32-byte block, including across
// frequencies and across FFT rows. Each synchronizing AIV must run once.
inline void PlanTailStores(Plan& s)
{
    const bool dynamic = s.tailAivs != 0;
    int phases = 1;
    if (s.p % 4) {
        if (!dynamic) {
            if (s.groups < 3 || s.cube.rows > 2 * s.cubeBlocks || 2 * s.cubeBlocks > MAX_TAIL_AIV)
                return;
            const int last = s.p - (s.groups - 1) * REFERENCE_LANES;
            phases = s.groups % 2 == 0 && last >= 4 ? 2 : 3;
        } else {
            bool even = true, wide = true, four = true;
            for (int row = 0; row < s.batch; ++row) {
                const auto& r = s.tailRows[row];
                if (r.count < 2)
                    return;
                even = even && r.count % 2 == 0;
                wide = wide && r.base >= 4;
                four = four && r.count % 4 == 0 && r.base >= 2;
            }
            if (!wide && !four)
                return;
            phases = wide ? (even ? 2 : 3) : 4;
        }
    }
    s.outputBlocks = 0;
    s.storePhases = phases;
    if (!dynamic && phases == 1)
        return;
    for (int row = 0; row < s.batch; ++row) {
        const int first = dynamic ? s.tailRows[row].first : row * s.groups;
        const int count = dynamic ? s.tailRows[row].count : s.groups;
        for (int group = 0; group < count; ++group) {
            // For an odd cycle or a short final group, isolate group zero
            // and alternate the other two phases. Four phases leave three
            // intervening groups when individual groups are very narrow.
            int owner = group % phases;
            if (phases == 3)
                owner = group == 0 ? 0 : 1 + group % 2;
            s.storeOwner[first + group] = static_cast<unsigned char>(owner);
            if (dynamic)
                s.tailParts[first + group].begin += row * s.n;
        }
    }
}

// Both the outer factor planner and the actual child use this decision.
// No coefficient generation or device allocations are needed to query it.
inline bool CanSplitRows(Plan& s, const AsdSip::OpParam::FftMixedCommon& fft, const AsdSip::OpParam::CubeTailPlan& c,
                         int aiv, int aic)
{
    if (!BuildFixedPlan(s, fft, c, aiv, aic))
        return false;
    const bool oneGroup = s.p <= REFERENCE_LANES && s.n >= 4 && s.batch <= 2 * aic;
    return !oneGroup && !PreferWholeRows(fft, c, aiv);
}

inline bool Prepare(Plan& out, const AsdSip::OpParam::FftMixedCommon& fft, const AsdSip::OpParam::CubeTailPlan& c,
                    int aiv, int aic, std::vector<float>& tw)
{
    using namespace AsdSip::OpParam;
    Plan s{};
    if (!CanSplitRows(s, fft, c, aiv, aic))
        return false;
    const int pairs = (s.batch * s.groups + 1) / 2;
    const int rounds = (pairs + s.cubeBlocks - 1) / s.cubeBlocks;
    if (rounds > 1) {
        Plan merged{};
        // Both candidates use the same Q and K/N matrix widths. Compare the
        // most loaded AIC's padded rows, not a measured time or shape table.
        if (BuildDynamicPlan(merged, fft, c, aiv, aic) && merged.tailLanes <= REFERENCE_LANES * rounds)
            s = merged;
    }
    PlanTailStores(s);
    s.referenceRounds = rounds;
    RemoveRedundantPrefixShards(s);
    s.prefixRoots = int(tw.size());
    const int local = s.prefix.n;
    // The full transform already owns the cosine and sine matrices for this Q.
    s.cubeWeights = CubeWeightOffset(s.n);
    tw.resize(s.prefixRoots + int(C2CAlignedRowFloats(local)));
    for (int k = 0; k < local; ++k) {
        const double angle = -6.28318530717958647692 * k / local;
        tw[s.prefixRoots + 2 * k] = float(std::cos(angle));
        tw[s.prefixRoots + 2 * k + 1] = float(std::sin(angle));
    }
    out = s;
    return true;
}
} // namespace row_split
