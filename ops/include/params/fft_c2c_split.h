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
#include <cstddef>
#include "params/fft_mixed_common.h"

namespace row_split {
using AsdSip::OpParam::MixedCommonTiling;
constexpr int OUTPUT_TILE = 256; // complex values, whole 32-byte blocks
constexpr int LANES = 8;
constexpr int REFERENCE_LANES = LANES;
constexpr int MAX_TAIL_AIV = 64;
struct TailRow {
    int first = 0, count = 0, base = 0, remainder = 0;
};
struct TailPart {
    int begin = 0, count = 0;
};

struct Plan {
    MixedCommonTiling prefix{}, cube{};
    int n = 0, p = 0, q = 0, batch = 0, shards = 0, span = 0, groups = 0;
    int width = 0, cubeBlocks = 0, outputBlocks = 0;
    int prefixRoots = 0, cubeWeights = 0, arenaStride = 0;
    int64_t workspaceFloats = 0; // per intermediate buffer
    int tailAivs = 0, tailLanes = 0;
    int tailXF = 0, tailPacked = 0, tailResult = 0, tailFragment = 0;
    TailRow tailRows[MAX_TAIL_AIV]{};
    TailPart tailParts[MAX_TAIL_AIV]{};
    int referenceRounds = 0;
    // Zero keeps Compact, one writes disjoint blocks, more uses ordered phases.
    int storePhases = 0;
    unsigned char storeOwner[MAX_TAIL_AIV]{};
};
// The fixed executor consumes the frozen 304-byte prefix of this plan.
static_assert(offsetof(Plan, tailAivs) == 304);
extern "C" void launch_row_split(const Plan*, void*, float*, float*, float*, float*, Plan*);
extern "C" void launch_row_split_dynamic(const Plan*, void*, float*, float*, float*, float*, Plan*);
} // namespace row_split
