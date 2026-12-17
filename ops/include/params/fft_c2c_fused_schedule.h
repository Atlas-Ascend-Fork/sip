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

namespace AsdSip::OpParam {
struct C2CFusedBlock {
    int32_t start, count, tiles;
    int32_t fullOddFrequencyMask, tailOddFrequencyMask;
};
// Scheduling metadata only. Factor order, coefficients and dataflow are unchanged.
struct C2CFusedSchedule {
    int32_t stride, capacity, tileRows, prefix, groups, rootFloats, resultBase, pairStep;
    C2CFusedBlock blocks[C2C_FUSED_MAX_BLOCKS];
};
struct C2CFusedTiling {
    MixedCommonTiling base;
    C2CFusedSchedule schedule;
};

// Low 16 bits store two mode bits per odd stage; the next eight bits mark fixed radices.
constexpr uint32_t C2R_FIXED_RADIX_SHIFT = 16;
constexpr uint32_t C2R_FOLDED_VEC = 1U << 24;
constexpr uint32_t C2R_FAST_RADIX = 1U << 25;
constexpr uint32_t C2R_EVEN_PAIRS = 1U << 26;
constexpr uint32_t R2C_HALF_PREFIX = 1U << 27;
constexpr uint32_t C2R_PREFIX_SPECIALIZED = 1U << 31;
enum class C2RStageMode : uint32_t { General, First, Packed, TwoFrequencies };
struct C2RVecBlock {
    int32_t start, count, tiles;
    uint32_t lastModes;
};
struct C2RVecSchedule {
    int32_t stride, capacity, tileRows;
    uint32_t fullModes;
};
// The per-AIV C2RVecBlock records follow this aligned header.
struct C2RVecTiling {
    MixedCommonTiling base;
    C2RVecSchedule schedule;
};
struct C2RCubeTiling {
    MixedCommonTiling base;
    uint32_t stageModes;
};
static_assert(sizeof(C2RVecTiling) % alignof(C2RVecBlock) == 0);
} // namespace AsdSip::OpParam
