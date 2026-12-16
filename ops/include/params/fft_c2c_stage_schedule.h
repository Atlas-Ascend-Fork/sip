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
    const int q = groupCount / row.blocks, rem = groupCount % row.blocks;
    for (int block = 0; block < row.blocks; ++block) {
        auto& b = s.blocks[block];
        b.start = (block * q + std::min(block, rem)) * t.rowGroup;
        b.count = std::min(t.rows - b.start, (q + (block < rem)) * t.rowGroup);
        b.tiles = (b.count + s.tileRows - 1) / s.tileRows;
    }
    return true;
}
} // namespace AsdSip::OpParam
