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
#include "fft_mixed_common.h"
#include "fft_c2c_fused_schedule.h"

namespace AsdSip::OpParam {
struct C2CRowSchedule {
    MixedCommonTiling tiling{};
    MixedCommonTilePlan tile{};
    CubeTailPlan cube{};
    int blocks = 0;
};
template <class Block>
inline void AssignMixedRows(Block& b, int block, int blocks, int groups, int groupSize, int rows, int tileRows)
{
    const int q = groups / blocks, rem = groups % blocks;
    b.start = (block * q + std::min(block, rem)) * groupSize;
    b.count = static_cast<int>(std::min<int64_t>(rows - b.start, int64_t(q + (block < rem)) * groupSize));
    b.tiles = 1 + (b.count - 1) / tileRows;
}

// Join two rows without reducing the active pairs or removing the next
// pipeline iteration. Phased stores alternate complete tiles, not rows.
inline bool PairShortHermitianRows(const FftMixedCommon& p, const CubeTailPlan& c, int blocks, MixedCommonTiling& t)
{
    if (p.pass != MixedCommonPass::Hermitian || !p.inverse || p.real2dAxis || p.complex2dAxis || !p.cubeTailAllowed ||
        !t.realCubePipeline || !c.tail || c.lanes != 8 || t.rowsPerAivTile != 1 || blocks <= 0 ||
        (p.alignedRealOutput && !p.phasedRealOutput))
        return false;
    const int prefix = RealFftSize(t.n) / c.tail;
    // Leave odd rows with a folded Vec prefix on their dedicated path.
    if (2 * prefix > c.lanes || (t.n % 2 && prefix > 1))
        return false;
    const int group = p.phasedRealOutput ? 2 : t.rowGroup;
    const int active = 2 * blocks;
    if (group % 2 || t.rows < 4 * active || t.rows % (active * group) ||
        (p.phasedRealOutput && (int64_t(group) * active * t.n) % 8))
        return false;
    auto pair = c;
    pair.rowsPerAivTile = 2;
    if (!UseRealCubePipeline(p, pair))
        return false;
    t.rowsPerAivTile = 2;
    t.rowGroup = group;
    return true;
}

// Compare the actual number of vector iterations in this tile. First-stage
// and packed V3/V5 execute one row at a time, while general kernels share lanes across rows.
inline bool FewerHermitianIterations(int size, int radix, int prev, int rows, int packedRows)
{
    const int part = size / radix;
    const int cols = 64 / packedRows;
    const int rowBatches = (rows + packedRows - 1) / packedRows;
    const int general = rowBatches * (part / prev); // called only with prev <= cols
    if (radix == 7 && prev > 1)
        return rowBatches * ((part + cols - 1) / cols) < general;
    const int wave = (64 / prev) * prev;
    return rows * ((part + wave - 1) / wave) < general;
}

inline bool UseR2CHalfPrefix(const MixedCommonTiling& t, const CubeTailPlan& c)
{
    // Paired lanes u and P-u are redundant only for real input.
    return t.pass == int(MixedCommonPass::Real) && !t.inverse && (t.n & 1) && c.tail && t.oddStages > 0 &&
           t.rowsPerAivTile == 1 && !t.realCubePipeline && t.n / c.tail > c.lanes;
}

// Every candidate uses the existing weight table. Only the independent
// columns per AIV and the number of input rows in a tile can change.
inline bool TryR2CTile(const FftMixedCommon& p, CubeTailPlan& c, MixedCommonTiling& t, int rows, int lanes)
{
    if (64 * lanes * c.kBlocks * c.width > 128 * 1024 || RealCubeUbBytes(t.n, rows, lanes, c.width) > 212 * 1024)
        return false;
    auto next = c;
    next.lanes = lanes;
    next.rowsPerAivTile = rows;
    if (t.realCubePipeline && !UseRealCubePipeline(p, next))
        return false;
    c = next;
    t.rowsPerAivTile = rows;
    return true;
}

inline void BalanceR2CCube(const FftMixedCommon& p, int aiv, CubeTailPlan& c, MixedCommonTiling& t)
{
    if (!c.tail || aiv <= 0)
        return;
    const int prefix = RealFftSize(t.n) / c.tail;
    if (UseR2CHalfPrefix(t, c)) {
        // Only P/2+1 columns reach Cube. Merge whole groups without
        // increasing padded work or disabling the half-spectrum path.
        const int live = prefix / 2 + 1;
        const int padded = (live + c.lanes - 1) / c.lanes * c.lanes;
        for (int j : {32, 16}) {
            // Moving to J32 must save at least two handshakes. A single
            // pair of J16 groups already uses the same padded width.
            if (j == 32 && padded / c.lanes - padded / j < 2)
                continue;
            if (j > c.lanes && j < prefix && padded % j == 0 && TryR2CTile(p, c, t, 1, j))
                return;
        }
        return;
    }
    if (t.realCubePipeline && c.rowsPerAivTile == 2 && c.lanes == 32 && prefix == 16 && t.rows <= aiv) {
        TryR2CTile(p, c, t, 1, 16);
        return;
    }
    // Pack short prefixes across rows only with full, balanced AIV groups.
    if (c.rowsPerAivTile != 1 || c.lanes != 8 || prefix > c.lanes || t.rows % (4 * aiv) != 0)
        return;
    for (int rows : {4, 2}) {
        const int live = rows * prefix;
        // A resident two-row J8 tile already fills the same padded
        // width per row as a four-row J16 tile and keeps two pipeline steps.
        if (rows == 4 && live > 8 && t.realCubePipeline)
            continue;
        if (live <= 16 && TryR2CTile(p, c, t, rows, live <= 8 ? 8 : 16))
            return;
    }
}

// Only adjacent R2C spectra can share a 32-byte store block. Keep a
// complete aligned group on one AIV unless every AIV needs at most one
// tile. In the latter case two phases suffice even with a dummy partner.
inline void ScheduleR2CRows(MixedCommonTiling& t, int aiv)
{
    const int floats = 2 * (t.n / 2 + 1);
    const int aligned = floats % 8 == 0 ? 1 : floats % 4 == 0 ? 2 : 4;
    const int tile = t.tail ? t.rowsPerAivTile : 1;
    t.rowGroup = std::max(tile, aligned);
    const bool phased = floats >= 4 && t.rows > tile && (t.rows - 1) / tile < aiv && aligned > tile;
    if (phased)
        t.rowGroup = tile;
    // A nonzero pitch identifies a scheduled forward real transform.
    t.complexRowStride = floats;
}

// Only the standalone whole-row Vec plan uses these options. Cube and split scheduling are independent.
struct C2RVecPolicy {
    bool fold = true;
    bool retile = true;
    bool fastRadix = true;
    bool evenPairs = true;
    bool dynamicFrequency = true;
};

inline bool PairVecFrequencies(int size, int r, int rows)
{
    // One pass for DC and the unpaired output, one for neighbouring positive frequencies.
    const int work = rows * (size / r), half = r / 2;
    const auto waves = [](int tasks) { return (tasks + 255) / 256; };
    const int pairs = work * (half / 2);
    return pairs >= 256 && waves(work * (1 + half % 2)) + waves(pairs) < waves(work * (1 + half));
}

inline uint32_t C2RStageModes(const MixedCommonTiling& t, int rows, bool allowEvenPacking = false, int foldedSize = 0,
                              const C2RVecPolicy* policy = nullptr)
{
    // Even C2R uses the half-size complex transform, with the original N for twiddles.
    const int size = foldedSize ? foldedSize : RealFftSize(t.n);
    const bool compareIterations = allowEvenPacking && !(t.n & 1);
    const bool pack = (t.n & 1) || (t.tail > 0 && rows == 1) || compareIterations;
    const int packedRows = rows >= 4 ? 4 : rows >= 2 ? 2 : 1;
    const int cols = 64 / packedRows;
    uint32_t modes = t.radix2Stages > 0 ? C2R_PREFIX_SPECIALIZED : 0;
    if (foldedSize)
        modes |= C2R_FOLDED_VEC;
    if (policy && policy->fastRadix)
        modes |= C2R_FAST_RADIX;
    if (policy && policy->evenPairs && !(t.n & 1) && rows * (size / 2) >= 256)
        modes |= C2R_EVEN_PAIRS;
    for (int i = 0; i < t.oddStages - (foldedSize != 0); ++i) {
        const int r = t.radix[i], prev = t.prev[i];
        auto mode = C2RStageMode::General;
        if (r == 11 || r == 13 || r == 17 || r == 19 || r == 23 || r == 29 || r == 31 || r == 37 || r == 43)
            modes |= 1U << (C2R_FIXED_RADIX_SHIFT + i);
        if (pack && (r == 3 || r == 5 || r == 7) && prev == 1)
            mode = C2RStageMode::First;
        else if (pack && (r == 3 || r == 5) && prev > 1 && prev <= 32 / packedRows)
            mode = C2RStageMode::Packed;
        else if (pack && r == 7 && prev > 1 && prev < cols && (size / 7 + cols - 1) / cols < size / 7 / prev)
            mode = C2RStageMode::Packed;
        else if (policy && policy->dynamicFrequency && r >= 11 && r <= 43) {
            if (PairVecFrequencies(size, r, rows))
                mode = C2RStageMode::TwoFrequencies;
        } else if (r >= 131 && r <= 251) {
            // A radix of 4k+1 pairs every non-DC positive frequency. A 4k+3 radix leaves one single output.
            const int butterflies = RealFftSize(t.n) / r;
            const int64_t pairedWork = int64_t(rows) * butterflies * (r / 4);
            if (t.twoFrequencies || r % 4 == 1 || pairedWork >= 256)
                mode = C2RStageMode::TwoFrequencies;
        } else if (r > 7 && t.twoFrequencies)
            mode = C2RStageMode::TwoFrequencies;
        if (compareIterations && (mode == C2RStageMode::First || mode == C2RStageMode::Packed) &&
            !FewerHermitianIterations(size, r, prev, rows, packedRows))
            mode = C2RStageMode::General;
        modes |= static_cast<uint32_t>(mode) << (2 * i);
    }
    return modes;
}

// Odd real inputs need only the positive prefix lanes. When the last
// prefix radix has a dedicated SIMD butterfly (3/5/7), retain that Vec
// path and only reduce the Cube groups. Larger radices can instead start
// with a real transform and run the remaining stages on fewer columns.
inline uint32_t R2CCubeModes(const MixedCommonTiling& t, const CubeTailPlan& c)
{
    if (!UseR2CHalfPrefix(t, c))
        return C2RStageModes(t, t.rowsPerAivTile, true);
    const int r = t.radix[t.oddStages - 1];
    const int work = r > 7 ? t.n / r * (r / 2 + 1) : 0;
    return C2RStageModes(t, 1, true, work) | R2C_HALF_PREFIX;
}

inline int BuildC2RVecSchedule(C2RVecTiling& out, MixedCommonTilePlan tile, int blocks, bool standalone = false,
                               const C2RVecPolicy* policy = nullptr)
{
    const auto& t = out.base;
    auto& s = out.schedule;
    s.stride = static_cast<int>(MixedRowStride(t.n % 2 ? 2 * t.n : t.n));
    const int groups = 1 + (t.rows - 1) / t.rowGroup;
    int foldedSize = 0;
    if (policy && policy->fold && (t.n & 1) && t.oddStages >= 2) {
        const int last = t.oddStages - 1;
        foldedSize = t.prev[last] * (t.radix[last] / 2 + 1);
        if (policy->retile) {
            s.stride = static_cast<int>(MixedRowStride(2 * foldedSize));
            const int available = MIXED_ARENA_FLOATS - 2 * t.n;
            const int busiest = (1 + (groups - 1) / blocks) * t.rowGroup;
            const auto rounds = [busiest](int count) { return count ? 1 + (busiest - 1) / count : INT32_MAX; };
            for (int buffers : {4, 3}) {
                const int cap = available / buffers / 8 * 8;
                const int count = cap / s.stride;
                if (count && (buffers == 4 || tile.buffers == 2 || rounds(count) < rounds(tile.rows)))
                    tile = {buffers == 4 ? 19 : 22, buffers, cap, count};
            }
        }
    }
    s.capacity = tile.capacity;
    s.tileRows = tile.rows;
    int cachedRows = tile.rows;
    uint32_t cachedModes = C2RStageModes(t, cachedRows, standalone, foldedSize, policy);
    auto* records = reinterpret_cast<C2RVecBlock*>(&out + 1);
    s.fullModes = cachedModes;
    for (int block = 0; block < blocks; ++block) {
        auto& b = records[block];
        AssignMixedRows(b, block, blocks, groups, t.rowGroup, t.rows, tile.rows);
        const int lastRows = b.count - (b.tiles - 1) * tile.rows;
        if (lastRows != cachedRows) {
            cachedRows = lastRows;
            cachedModes = lastRows == tile.rows ? s.fullModes :
                                                  C2RStageModes(t, lastRows, standalone, foldedSize, policy);
        }
        b.lastModes = cachedModes;
    }
    return tile.key;
}
inline bool BuildC2CFusedSchedule(const C2CRowSchedule& row, C2CFusedTiling& out)
{
    out = {};
    const auto& t = row.tiling;
    if (t.pass != 0 || row.blocks < 1 || row.blocks > C2C_FUSED_MAX_BLOCKS || t.rowGroup < 1)
        return false;
    out.base = t;
    auto& s = out.schedule;
    if (row.cube.tail) {
        if (row.cube.direct || row.cube.lanes < 1)
            return false;
        s.tileRows = 1;
        s.prefix = t.n / t.tail;
        s.groups = (s.prefix + row.cube.lanes - 1) / row.cube.lanes;
        s.rootFloats = (2 * t.n + 511) / 512 * 512;
        s.stride = s.rootFloats;
        s.resultBase = s.rootFloats + 2 * s.stride + 4 * row.cube.lanes * row.cube.width;
        s.pairStep = 2 * row.blocks * t.rowGroup;
        for (int block = 0; block < row.blocks; ++block) {
            auto& b = s.blocks[block];
            b.start = 2 * block * t.rowGroup;
        }
        return s.resultBase + C2CResultFloats(row.cube) <= MIXED_ARENA_FLOATS;
    }
    if (row.tile.key != 19 && row.tile.key != 22 && row.tile.key != 26)
        return false;
    s.stride = int(MixedRowStride(2 * t.n));
    s.capacity = row.tile.capacity;
    s.tileRows = row.tile.rows;
    if (s.tileRows < 1)
        return false;
    const int groupCount = (t.rows - 1) / t.rowGroup + 1;
    for (int block = 0; block < row.blocks; ++block) {
        auto& b = s.blocks[block];
        AssignMixedRows(b, block, row.blocks, groupCount, t.rowGroup, t.rows, s.tileRows);
    }
    return true;
}
} // namespace AsdSip::OpParam
