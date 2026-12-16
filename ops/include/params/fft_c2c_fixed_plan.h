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
#include <algorithm>
#include <cmath>
#include <vector>

namespace row_split {
inline bool SplitTailSupported(const AsdSip::OpParam::CubeTailPlan& c)
{
    // A split reuses the whole row's two resident weight tiles. Its AIV lane
    // count is determined separately, after the prefix has written its shards.
    return c.tail && !c.direct && c.kBlocks == 1 && c.outBlocks == 1 &&
           (c.width == 16 || c.width == 32 || c.width == 48 || c.width == 64);
}

inline bool BuildFixedPlan(Plan& out, const AsdSip::OpParam::FftMixedCommon& fft,
                           const AsdSip::OpParam::CubeTailPlan& c, int aiv, int aic)
{
    using namespace AsdSip::OpParam;
    constexpr int LANES = REFERENCE_LANES;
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
    s.groups = (s.p + LANES - 1) / LANES;
    s.width = c.width;
    s.cubeBlocks = std::min({aic, aiv / 2, s.batch * ((s.shards + 1) / 2), (s.batch * s.groups + 1) / 2});
    s.outputBlocks = std::min(aiv, (s.batch * s.n + OUTPUT_TILE - 1) / OUTPUT_TILE);
    if (s.shards < 2 || !BuildMixedCommonTiling(fft, s.prefix))
        return false;
    s.prefix.n = s.p * s.span;
    s.prefix.tail = 0;
    s.prefix.rows = 1;
    s.prefix.rowGroup = 1;
    s.arenaStride = int(C2CAlignedRowFloats(s.span * s.groups * LANES));
    // Full roots for the crossing twiddle, local FFT roots, two data buffers.
    if (C2CAlignedRowFloats(s.n) + C2CAlignedRowFloats(s.prefix.n) + 2 * s.arenaStride > MIXED_ARENA_FLOATS)
        return false;
    // The prefix writes one pre-twisted LANES-wide tile per logical tail row.
    // Its two AIV partners handle adjacent tiles, even when they belong to one FFT.
    s.cube.n = LANES * s.q;
    s.cube.tail = s.q;
    s.cube.rows = s.batch * s.groups;
    s.cube.complexRowStride = 2 * s.cube.n;
    s.cube.rowGroup = s.cube.rowsPerAivTile = s.cube.kBlocks = s.cube.outBlocks = 1;
    s.workspaceFloats = int64_t(s.cube.rows) * s.cube.complexRowStride;
    out = s;
    return true;
}
} // namespace row_split
