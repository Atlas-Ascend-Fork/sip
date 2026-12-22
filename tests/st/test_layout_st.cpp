/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "tests/common/st_device_test.h"
#include "base_api.h"
#include "fft_api.h"

using AsdSip::OpTestEnd;
using AsdSip::OpTestInit;
using AsdSip::TensorContext;
using SipSt::ComplexValues;

// A zero dist selects contiguous slices; omit the optional workspace explicitly.
TEST(TestSwapLast2AxesPositive, PermutesComplexSlices)
{
    auto stream = OpTestInit(0);
    constexpr int64_t BATCH = 2;
    constexpr int64_t ROW = 3;
    constexpr int64_t COL = 4;
    auto input = ComplexValues(BATCH * ROW * COL);
    std::vector<std::complex<float>> output(input.size());
    SipSt::Tensor in;
    SipSt::Tensor out;
    ASSERT_EQ(in.Create(input, {BATCH, ROW, COL}, ACL_COMPLEX64), 0);
    ASSERT_EQ(out.Create(output, {BATCH, COL, ROW}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::swapLast2Axes(in.value, out.value, stream), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    out.Read(output);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t row = 0; row < ROW; ++row) {
            for (int64_t col = 0; col < COL; ++col) {
                EXPECT_EQ(output[(batch * COL + col) * ROW + row], input[(batch * ROW + row) * COL + col]);
            }
        }
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftShift, TestShiftEvenEven)
{
    auto stream = OpTestInit(0);
    constexpr int64_t ROW = 4;
    constexpr int64_t COL = 6;
    constexpr int64_t BATCH = 2;
    auto input = ComplexValues(BATCH * ROW * COL);
    std::vector<std::complex<float>> output(input.size());
    SipSt::Tensor in;
    SipSt::Tensor out;
    ASSERT_EQ(in.Create(input, {static_cast<int64_t>(input.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(out.Create(output, {BATCH, ROW, COL}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdFftShift(ROW, COL, BATCH, 0, in.value, out.value, stream, nullptr),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    out.Read(output);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t row = 0; row < ROW; ++row) {
            for (int64_t col = 0; col < COL; ++col) {
                const int64_t dstRow = (row + (ROW + 1) / 2) % ROW;
                const int64_t dstCol = (col + (COL + 1) / 2) % COL;
                EXPECT_EQ(output[(batch * ROW + dstRow) * COL + dstCol], input[(batch * ROW + row) * COL + col]);
            }
        }
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestIfftShift, TestShiftScaleOddOdd)
{
    auto stream = OpTestInit(0);
    constexpr int64_t ROW = 3;
    constexpr int64_t COL = 5;
    constexpr int64_t BATCH = 2;
    constexpr double SCALE = 0.125;
    auto input = ComplexValues(BATCH * ROW * COL);
    std::vector<std::complex<float>> output(input.size());
    SipSt::Tensor in;
    SipSt::Tensor out;
    ASSERT_EQ(in.Create(input, {static_cast<int64_t>(input.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(out.Create(output, {BATCH, ROW, COL}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdIfftShift(ROW, COL, BATCH, 0, SCALE, in.value, out.value, stream, nullptr),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    out.Read(output);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t row = 0; row < ROW; ++row) {
            for (int64_t col = 0; col < COL; ++col) {
                const int64_t dstRow = (row + ROW / 2) % ROW;
                const int64_t dstCol = (col + COL / 2) % COL;
                const auto expected = input[(batch * ROW + row) * COL + col] * static_cast<float>(SCALE);
                EXPECT_EQ(output[(batch * ROW + dstRow) * COL + dstCol], expected);
            }
        }
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}
