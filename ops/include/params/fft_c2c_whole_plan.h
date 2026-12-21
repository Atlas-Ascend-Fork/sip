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
#include "fft_mixed_common.h"
#include "fft_c2c_fused_schedule.h"

namespace AsdSip::OpParam {
// The single synchronization is valid only if every launched AIV owns at most one row.
// Even and odd stores are ordered, including the inactive final partner.
inline bool CanOrderC2CStores(const FftMixedCommon& p, bool cube, int aiv, int aic)
{
    const int blocks = C2CAvailableBlocks(cube, aiv, aic);
    return IndependentC2C(p) && p.n >= 4 && p.n % 4 != 0 && p.rows > 1 && p.rows <= (cube ? 2 : 1) * blocks;
}

// The host coefficient builder and the kernel tiler must agree on the weight dimensions.
struct C2CWholePlan {
    CubeTailPlan cube;
    int rows = 1;
    bool vectorDc = false;
    bool pipeline = false;
    bool cacheWeights = false;
    bool reusePack = false;
};

// One L1 allocation per AIC. Reserve both input slots before the packed cosine and sine tiles.
inline bool CacheC2CWeights(const C2CWholePlan& plan, int blocks, uint64_t l1Bytes)
{
    const auto& c = plan.cube;
    if (c.direct || (c.lanes != 8 && c.lanes != 16) || c.kBlocks <= 1 || blocks < 1)
        return false;
    // Reuse both input stages in L0A and hold one complete K sweep in L0B.
    // This also batches transfers and MMADs for an AIC with only one group.
    if (c.outBlocks <= 1 || 32 * c.lanes * c.kBlocks * c.width > 64 * 1024 ||
        4 * c.kBlocks * c.width * c.width > 32 * 1024)
        return false;
    const int inputs = 64 * c.lanes * c.kBlocks * c.width;
    const int weights = 8 * c.kBlocks * c.outBlocks * c.width * c.width;
    return uint64_t(inputs + weights) <= l1Bytes;
}
inline bool InverseFusedRow(const FftMixedCommon& p)
{
    return p.fused2dRow && p.inverse && p.pass == MixedCommonPass::Complex && p.cubeTailAllowed && !p.complex2dAxis;
}

// A single-block group no longer needs its pack after the UB-to-L1 copy.
// When three slots do not fit, reuse the two return slots for packing.
inline void PlanCubeGroupPipeline(C2CWholePlan& plan, int prefix, int stride)
{
    const auto& c = plan.cube;
    if (!c.direct && c.kBlocks == 1 && c.outBlocks == 1 && prefix > c.lanes) {
        const int room = MIXED_ARENA_FLOATS - 3 * stride;
        const int slot = 4 * c.lanes * c.width;
        plan.reusePack = !plan.vectorDc && 2 * slot <= room && room < 3 * slot;
        plan.pipeline = 3 * slot <= room || plan.reusePack;
    }
}

inline C2CWholePlan ChooseC2CTile(const FftMixedCommon& p, CubeTailPlan cube, int aiv, int aic)
{
    C2CWholePlan plan{ChooseWholeLanes(p, cube)};
    auto& c = plan.cube;
    if (!c.tail || (!IndependentC2C(p) && !InverseFusedRow(p)))
        return plan;
    const int prefix = int(p.n) / c.tail;
    const int stride = (2 * int(p.n) + 511) / 512 * 512;
    // The inverse keeps its own factorization, row layout and signed weights.
    if (InverseFusedRow(p)) {
        PlanCubeGroupPipeline(plan, prefix, stride);
        return plan;
    }
    // Ordered stores synchronize after the final group. A single row per AIV
    // can still alternate the two group return slots before that barrier.
    const bool ordered = CanOrderC2CStores(p, true, aiv, aic);
    const int blocks = C2CAvailableBlocks(true, aiv, aic);
    // The direct kernel can already overlap successive rows. Only move DC to
    // Vector if there is no second row per AIV to overlap.
    if (blocks < 1 || (c.direct && p.rows > 2 * blocks))
        return plan;
    const int group = p.alignedComplexRows ? 1 : C2CCompactRowGroup(p.n);
    const bool blocked = c.kBlocks > 1 || c.outBlocks > 1;
    if (!ordered && prefix < 8) {
        for (int rows : {4, 2}) {
            // Keep all fragments of a shared GM block on one AIV, even when
            // the compute tile contains only two of its four assigned rows.
            const int rowGroup = blocked && group > rows ? group : rows;
            if (rowGroup % group || rowGroup % rows || p.rows % rowGroup || p.rows < 2 * blocks * rowGroup)
                continue;
            const int lanes = prefix * rows <= 8 ? 8 : prefix * rows <= 16 ? 16 : 32;
            auto tile = c;
            tile.lanes = lanes;
            const int ub = (1 + 2 * rows) * stride + 4 * lanes * c.width + C2CResultFloats(tile);
            if (ub > MIXED_ARENA_FLOATS || 64 * lanes * c.kBlocks * c.width > 128 * 1024)
                continue;
            c.lanes = lanes;
            plan.rows = rows;
            return plan;
        }
    }
    // The extra DC column may have pushed NB or the entire tile beyond a boundary.
    const int half = c.tail / 2;
    if (!ordered && half % 16 == 0) {
        const int width = half < c.width ? half : c.width;
        if (half > 0 && half % width == 0 && (width < c.width || half / width < c.outBlocks)) {
            c.width = width;
            c.kBlocks = c.outBlocks = half / width;
            plan.vectorDc = true;
        }
    }
    PlanCubeGroupPipeline(plan, prefix, stride);
    return plan;
}
inline C2CWholePlan BuildWholeC2CPlan(const FftMixedCommon& p, CubeTailPlan cube, int aiv, int aic, uint64_t l1Bytes)
{
    auto plan = ChooseC2CTile(p, cube, aiv, aic);
    if (IndependentC2C(p) && cube.tail)
        plan.cacheWeights = CacheC2CWeights(plan, C2CAvailableBlocks(true, aiv, aic), l1Bytes);
    return plan;
}
inline void ConfigureWholeCube(MixedCommonTiling& t, const C2CWholePlan& whole)
{
    if (whole.rows > t.rowGroup)
        t.rowGroup = whole.rows;
    if (whole.vectorDc)
        t.kBlocks = t.outBlocks = whole.cube.kBlocks;
}
inline bool ConfigureCubeRows(C2CFusedSchedule& s, const C2CWholePlan& whole)
{
    if (!whole.cube.tail)
        return true;
    if (whole.rows > 1) {
        s.tileRows = whole.rows;
        s.groups = (s.prefix * s.tileRows + whole.cube.lanes - 1) / whole.cube.lanes;
        s.resultBase = s.rootFloats + 2 * s.tileRows * s.stride + 4 * whole.cube.lanes * whole.cube.width;
    }
    if (whole.reusePack)
        s.resultBase = s.rootFloats + 2 * s.stride;
    const int slots = whole.pipeline ? 2 : 1;
    return s.resultBase + slots * C2CResultFloats(whole.cube) <= MIXED_ARENA_FLOATS;
}
inline int C2CWholeKernelKey(int key, const C2CWholePlan& whole, bool ordered)
{
    // Keep all original keys unchanged. Specializations use separate key ranges.
    if (whole.cacheWeights)
        return key + (ordered ? 6000 : whole.vectorDc ? 7000 : 5000);
    if (ordered)
        return whole.cube.tail ? key + (whole.pipeline ? 8000 : 1000) : 119;
    if (whole.vectorDc)
        return key + (whole.pipeline ? 4000 : 2000);
    return whole.pipeline ? key + 3000 : key;
}
} // namespace AsdSip::OpParam
