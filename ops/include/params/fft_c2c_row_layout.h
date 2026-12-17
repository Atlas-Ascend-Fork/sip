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
#include <string>

namespace AsdSip::OpParam {
// Strides/counts use float elements; n is the FFT length for either C2C or C2R.
constexpr int64_t C2CAlignedRowFloats(int64_t n) { return (2 * n + 7) / 8 * 8; }
constexpr int C2CCompactRowGroup(int64_t n) { return n % 4 == 0 ? 1 : n % 2 == 0 ? 2 : 4; }
constexpr int C2C_LAYOUT_TILE_FLOATS = 8192;
constexpr int C2C_FUSED_MAX_BLOCKS = 64;
struct FftC2CRowLayout {
    int32_t n = 0, rows = 0, inputStride = 0, outputStride = 0;
    bool Valid() const
    {
        if (n < 1 || n > (INT32_MAX - 7) / 2 || rows < 1)
            return false;
        const int64_t logical = 2 * int64_t(n), aligned = C2CAlignedRowFloats(n);
        return (inputStride == logical && outputStride == aligned) ||
               (inputStride == aligned && outputStride == logical) ||
               (inputStride == (int64_t(n) + 7) / 8 * 8 && outputStride == n);
    }
    int64_t InputFloats() const { return int64_t(rows) * inputStride; }
    int64_t OutputFloats() const { return int64_t(rows) * outputStride; }
    bool operator==(const FftC2CRowLayout& p) const
    {
        return n == p.n && rows == p.rows && inputStride == p.inputStride && outputStride == p.outputStride;
    }
    std::string ToString() const
    {
        return "FftC2CRowLayout n=" + std::to_string(n) + " rows=" + std::to_string(rows) +
               " input_stride=" + std::to_string(inputStride) + " output_stride=" + std::to_string(outputStride);
    }
};
// Expand independent rows before choosing per-core UB tiles. Each Cube group
// has two AIV participants, including the dummy partner of an odd batch.
inline int C2CAvailableBlocks(bool cube, int aivCores, int aicCores)
{
    if (aivCores < 1 || (cube && (aicCores < 1 || aivCores < 2)))
        return 0;
    const int available = cube ? (aicCores < aivCores / 2 ? aicCores : aivCores / 2) : aivCores;
    return available < C2C_FUSED_MAX_BLOCKS ? available : C2C_FUSED_MAX_BLOCKS;
}
inline int C2CRowBlockCount(int64_t rows, bool cube, int aivCores, int aicCores, int rowGroup = 1)
{
    if (rows < 1 || rowGroup < 1)
        return 0;
    const int available = C2CAvailableBlocks(cube, aivCores, aicCores);
    const int64_t rowsPerBlockGroup = int64_t(rowGroup) * (cube ? 2 : 1);
    const int64_t tasks = (rows - 1) / rowsPerBlockGroup + 1;
    return int(tasks < available ? tasks : available);
}
// A Vec block owns consecutive complete groups. Cube partners take alternating
// groups and revisit them in waves. Only real output rows count as work.
inline bool C2CCompactRowsBalanced(int64_t rows, int group, bool cube, int aiv, int aic)
{
    if (rows < 1 || group < 1)
        return false;
    const int blocks = C2CAvailableBlocks(cube, aiv, aic);
    const int lanes = cube ? 2 * blocks : blocks;
    const int64_t groups = (rows - 1) / group + 1;
    if (lanes < 1 || groups < lanes)
        return false;
    const int64_t idealPeak = (rows - 1) / lanes + 1;
    if (cube) {
        const int64_t wave = int64_t(lanes) * group, tail = rows % wave;
        const int64_t peak = rows / wave * group + (tail < group ? tail : group);
        return peak == idealPeak;
    }
    return lanes == 1 || ((groups - 1) / lanes + 1) * group == idealPeak;
}
} // namespace AsdSip::OpParam
