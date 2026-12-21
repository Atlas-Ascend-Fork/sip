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
#include <cstdint>
#include <limits>
#include "params/fft_c2c_row_layout.h"

namespace AsdSip::fft2d {
// The caller has validated both extents (1..2^27) and the positive int32 batch.
// Keep the tensor extent in bytes representable before forming any group offset.
inline int64_t C2CGroupSize(int64_t h, int64_t w, int64_t batch)
{
    constexpr int64_t complexBytes = 2 * sizeof(float);
    const int64_t points = h * w;
    if (batch > std::numeric_limits<int64_t>::max() / complexBytes / points)
        return 0;

    // Either contiguous axis may have its own padded row stride. Keep a
    // single matrix on its existing axis checks even when it exceeds 2 GiB.
    const int64_t floats = std::max(h * OpParam::C2CAlignedRowFloats(w), w * OpParam::C2CAlignedRowFloats(h));
    const int64_t capacity = INT32_MAX / int64_t(sizeof(float)) / floats;
    if (batch <= capacity || batch == 1)
        return batch;

    // Never widen a multi-matrix group from a byte limit to a float limit.
    // If a complete alignment quantum cannot fit, only an individually
    // aligned matrix with addressable local float indices can be repeated.
    const int64_t quantum = OpParam::C2CCompactRowGroup(points);
    if (capacity < quantum)
        return quantum == 1 && floats <= INT32_MAX ? 1 : 0;
    return capacity / quantum * quantum;
}
} // namespace AsdSip::fft2d
