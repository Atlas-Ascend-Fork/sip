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
#include "fft_c2r_split_plan.h"
#include "fft_c2c_stage_schedule.h"

namespace r2c_split {
using c2r_split::LANES;
using c2r_split::OUTPUT_TILE;
using c2r_split::Plan;
extern "C" void launch_r2c_split(const Plan*, void*, float*, float*, float*, float*, Plan*, int, bool);

// Each residue has a segment for all first-stage phases followed by
// the remaining multiples of the first radix. Ordinary complex prefixes
// only consume the final rotation of each live column.
inline int ForwardPhaseCount(int n, int p, int radix)
{
    if (radix == 1)
        return n % 2 ? p / 2 + 1 : p;
    const int d = p / radix;
    return d * (radix / 2 + 1) + d / 2 + 1;
}

// Cube weights are already built. Keep the even output roots in front
// and reuse the rest of the original N-point table. All values are copied
// by their original index to retain exactly the same FP32 coefficients.
inline void PackForwardRoots(const Plan& s, int radix, std::vector<float>& tw)
{
    const int d = s.p / radix, cols = radix / 2 + 1;
    const int phases = ForwardPhaseCount(s.n, s.p, radix);
    const int start = s.cubeRoots - s.prefixRoots;
    std::vector<float> packed(start + 2 * phases * s.q);
    auto put = [&](int offset, int k) {
        packed[offset] = tw[2 * k];
        packed[offset + 1] = tw[2 * k + 1];
    };
    for (int k = 0; k < s.p; ++k)
        put(2 * k, (s.n / s.p) * k);
    for (int a = 0; a < s.q; ++a) {
        int at = start + 2 * a * phases;
        if (radix == 1) {
            for (int k = 0; k < phases; ++k)
                put(at + 2 * k, (s.n % 2 ? 1 : 2) * a * k);
            continue;
        }
        for (int j = 0; j < d; ++j) {
            for (int u = 0; u < cols; ++u) {
                put(at, (j * s.q + a) * u);
                at += 2;
            }
        }
        for (int k = 0; k <= d / 2; ++k)
            put(at + 2 * k, a * k * radix);
    }
    std::copy(packed.begin(), packed.end(), tw.begin() + s.prefixRoots);
}

// A wider tail may replace two or three rounds only if the busiest
// AIV still has at most the old padded work. Keep the eight-lane route
// when one pass is enough or when any of the arena checks fail.
inline int ForwardTailLanes(const Plan& s, const AsdSip::OpParam::CubeTailPlan& c, int live, int rounds, int aiv,
                            int aic)
{
    using namespace AsdSip::OpParam;
    if ((rounds != 2 && rounds != 3) || c.width == 16 || (rounds == 3 && c.width == 64))
        return LANES;
    const int lanes = rounds * LANES;
    const int groups = (live + lanes - 1) / lanes;
    if (s.batch * groups > std::min(aiv / 2, aic) * 2)
        return LANES;
    const int row = (2 * lanes * s.q + 511) / 512 * 512;
    if (3 * row + 12 * lanes * c.width > MIXED_ARENA_FLOATS || 64 * lanes * c.width * c.kBlocks > 128 * 1024)
        return LANES;
    return lanes;
}

// The fused epilogue owns one whole spectrum. Every AIV including a
// dummy partner can safely reach a single barrier after its last store.
inline bool FuseForwardOutput(const Plan& s)
{
    return s.batch == 1 && (s.n & 1) && s.cube.n == LANES * s.q && s.cube.kBlocks == 1 &&
           (s.width == 32 || s.width == 48 || s.width == 64) && s.groups <= 2 * s.cubeBlocks;
}

// Return the leading real radix, 1 for a full complex prefix, or 0 to keep whole rows.
// Each input shard owns complete P-point transforms at consecutive residues
// modulo Q. The second launch owns groups of J independent prefix frequencies.
inline int PrepareForward(Plan& out, const AsdSip::OpParam::FftMixedCommon& fft, const AsdSip::OpParam::CubeTailPlan& c,
                          int aiv, int aic)
{
    using namespace AsdSip::OpParam;
    if (fft.pass != MixedCommonPass::Real || fft.inverse || fft.real2dAxis || fft.complex2dAxis ||
        !fft.cubeTailAllowed || !c2r_split::CanPairSplitCube(c, fft.rows, aiv, aic))
        return 0;
    Plan s{};
    const bool odd = fft.n % 2;
    if (!BuildMixedCommonTiling(fft, s.prefix) || s.prefix.rowsPerAivTile != 1 || s.prefix.realCubePipeline ||
        (odd && !UseR2CHalfPrefix(s.prefix, c)))
        return 0;
    auto whole = c;
    auto full = s.prefix;
    BalanceR2CCube(fft, aiv, whole, full);
    s.n = int(fft.n);
    s.batch = int(fft.rows);
    s.q = c.tail;
    s.p = RealFftSize(s.n) / s.q;
    const int live = odd ? s.p / 2 + 1 : s.p;
    const int groups = (live + whole.lanes - 1) / whole.lanes;
    // Small real radices retain the full, dedicated SIMD prefix.
    int r = 1;
    if (odd && s.prefix.radix[s.prefix.oddStages - 1] > 7)
        r = s.prefix.radix[--s.prefix.oddStages];
    s.groups = (live + LANES - 1) / LANES;
    const int limit = std::min(s.q, aiv / s.batch);
    if (limit < 3)
        return 0;
    s.span = (s.q + limit - 1) / limit;
    s.shards = (s.q + s.span - 1) / s.span;
    s.prefixBlocks = s.batch * s.shards;
    s.cubeBlocks = std::min({aic, aiv / 2, (s.batch * s.groups + 1) / 2});
    // Compare tail rounds on the busiest AIV after lane rebalancing.
    // The two intermediate writes cost more for the cheap SIMD front end.
    // Even transforms also need mirrored reads to reconstruct the output.
    const int rounds = (s.batch * s.groups + 2 * s.cubeBlocks - 1) / (2 * s.cubeBlocks);
    const int minSavedRounds = odd ? (r > 1 ? 2 : 3) : 4;
    if (s.shards < 3 || groups - rounds < minSavedRounds)
        return 0;
    if (!odd && (!s.prefix.oddStages || s.prefix.radix[s.prefix.oddStages - 1] <= 7))
        return 0;
    const int lanes = ForwardTailLanes(s, c, live, rounds, aiv, aic);
    s.groups = (live + lanes - 1) / lanes;
    s.cubeBlocks = std::min({aic, aiv / 2, (s.batch * s.groups + 1) / 2});
    // The odd first stage reduces P to P/r. Packed even input has P
    // complex values. Internal butterflies use just the P-point roots.
    s.prefix.n = s.p;
    s.prefix.pass = int(MixedCommonPass::Complex);
    s.prefix.tail = 0;
    s.prefix.rows = s.prefix.rowGroup = 1;
    s.cubeWeights = CubeWeightOffset(s.n);
    s.prefixRoots = odd ? 0 : (s.n / 2 + 9) / 8 * 8;
    s.cubeRoots = s.prefixRoots + (2 * s.p + 7) / 8 * 8;
    if (s.cubeRoots + 2 * s.q * ForwardPhaseCount(s.n, s.p, r) > s.cubeWeights)
        return 0;
    const int work = s.span * (s.p / r) * (r / 2 + 1);
    const int pitch = s.groups * lanes;
    s.arenaStride = (std::max({s.n, 2 * work, 2 * pitch * s.span}) + 7) / 8 * 8;
    if (s.cubeWeights + 2 * s.arenaStride > MIXED_ARENA_FLOATS)
        return 0;
    s.width = c.width;
    s.cube.n = lanes * s.q;
    s.cube.rows = s.batch * s.groups;
    s.cube.tail = s.q;
    s.cube.complexRowStride = 2 * s.cube.n;
    s.cube.rowGroup = s.cube.rowsPerAivTile = 1;
    s.cube.kBlocks = c.kBlocks;
    s.cube.outBlocks = c.outBlocks;
    s.workspaceFloats = int64_t(s.cube.rows) * s.cube.complexRowStride;
    const int output = s.batch * (s.n / 2 + 1);
    s.outputBlocks = FuseForwardOutput(s) ? 2 * s.cubeBlocks : std::min(aiv, (output + OUTPUT_TILE - 1) / OUTPUT_TILE);
    if (!odd) {
        const int units = (output + 3) / 4;
        const int cached = 2 * pitch * s.q + (s.n / 2 + 9) / 8 * 8;
        if (cached + 8 * ((units + s.outputBlocks - 1) / s.outputBlocks) > MIXED_ARENA_FLOATS)
            return 0;
    }
    out = s;
    return r;
}
} // namespace r2c_split
