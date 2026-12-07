/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Slice/Concat 宿主入口 dim/concatDim 范围校验负向用例（issue #749）：修复前
// outDims.at(dim)/dims.at(concatDim) 在 dim/concatDim 为负值或越界时抛 std::out_of_range
// 异常穿透宿主函数边界；修复后入口显式校验范围并返回 ACL_ERROR_INVALID_PARAM。
// 范围校验位于任何 ACL 调用之前，纯宿主描述符即可驱动，无需设备环境。

#include <gtest/gtest.h>
#include "base_inner_api.h"

using namespace AsdSip;
using namespace Mki;

namespace {

Tensor MakeTensor(const SVector<int64_t>& dims)
{
    Tensor tensor;
    tensor.desc = {TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, dims};
    return tensor;
}
} // namespace

TEST(TestBaseDimRangeNegative, TestSliceRejectNegativeDim)
{
    Tensor inTensor = MakeTensor({4, 6});
    Tensor outTensor;
    EXPECT_EQ(Slice(inTensor, outTensor, -1, 0, 2, 1, nullptr, nullptr), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
}

TEST(TestBaseDimRangeNegative, TestSliceRejectDimEqualNdim)
{
    Tensor inTensor = MakeTensor({4, 6});
    Tensor outTensor;
    EXPECT_EQ(Slice(inTensor, outTensor, 2, 0, 2, 1, nullptr, nullptr), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
}

TEST(TestBaseDimRangeNegative, TestConcatRejectNegativeDim)
{
    Tensor inTensorA = MakeTensor({4, 6});
    Tensor inTensorB = MakeTensor({4, 2});
    Tensor outTensor;
    EXPECT_EQ(Concat(inTensorA, inTensorB, outTensor, -1, nullptr, nullptr),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
}

TEST(TestBaseDimRangeNegative, TestConcatRejectDimEqualNdim)
{
    Tensor inTensorA = MakeTensor({4, 6});
    Tensor inTensorB = MakeTensor({4, 2});
    Tensor outTensor;
    EXPECT_EQ(Concat(inTensorA, inTensorB, outTensor, 2, nullptr, nullptr), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
}
