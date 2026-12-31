/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <vector>
#include "fftcore/fft_core_common_func.h"

namespace {
int64_t RadixProduct(const std::vector<int64_t>& v)
{
    int64_t prod = 1;
    for (int64_t r : v) {
        prod *= r;
    }
    return prod;
}
} // namespace

TEST(MixRadixLongTest, RadixLen243FactorizesTo243)
{
    std::vector<int64_t> radixVec;
    InitMixRadixLong(243, radixVec);
    EXPECT_EQ(radixVec, (std::vector<int64_t>{9, 27}));
    EXPECT_EQ(RadixProduct(radixVec), 243);
}
