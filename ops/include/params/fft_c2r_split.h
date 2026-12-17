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
#include "params/fft_mixed_common.h"

namespace c2r_split {
using AsdSip::OpParam::MixedCommonTiling;
constexpr int MAX_AIV_PER_ROW = 8;
constexpr int LANES = 8;
constexpr int OUTPUT_TILE = 256; // Whole 32-byte output blocks
constexpr int CACHED_ROW_FLOATS = 2 * 12288;

// Host-only dispatch, separate from the tiling copied to the device.
struct VecTailSchedule {
    int parts = 1;
    bool foldOdd = false;
};

struct Plan {
    MixedCommonTiling prefix{}, cube{};
    int n = 0, p = 0, q = 0, batch = 0, shards = 0, span = 0, groups = 0;
    int width = 0, cubeBlocks = 0, outputBlocks = 0;
    int prefixRoots = 0, cubeRoots = 0, arenaStride = 0;
    int prefixBlocks = 0, cubeWeights = 0;
    int64_t workspaceFloats = 0; // per intermediate buffer
};
extern "C" void launch_c2r_split(const Plan*, void*, float*, float*, float*, float*, Plan*, const VecTailSchedule*);
} // namespace c2r_split
