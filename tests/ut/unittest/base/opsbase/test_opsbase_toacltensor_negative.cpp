/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <string>
#include "aclnn/acl_meta.h"
#include "mki/tensor.h"
#include "utils/mem_base_inner.h"

namespace {
constexpr const char* OVERFLOW_MSG = "tensor storage size overflows int64";

// 仅描述符即可: 溢出防护路径在 aclCreateTensor 之前返回, 不访问设备数据
Mki::Tensor MakeTensor(std::initializer_list<int64_t> dims)
{
    Mki::Tensor tensor;
    tensor.desc.dims = Mki::SVector<int64_t>(dims);
    tensor.desc.dtype = Mki::TENSOR_DTYPE_FLOAT;
    static float placeholder = 0.0f;
    tensor.data = &placeholder;
    return tensor;
}

bool MessageContains(const Mki::Status& status, const char* text)
{
    return std::string(status.Message()).find(text) != std::string::npos;
}
} // namespace

class TestToAclTensorNegative : public testing::Test {};

// 默认 stride 分支: 维度后缀连乘溢出 int64, 防护拒绝而非回绕为负值 stride 下发(issue #886)
TEST_F(TestToAclTensorNegative, DefaultStrideMulOverflowRejected)
{
    // stride[1] = 2^32, stride[0] = 2^31 * 2^32 = 2^63 > INT64_MAX
    Mki::Tensor tensor = MakeTensor({2, 2147483648LL, 4294967296LL});
    aclTensor* out = nullptr;
    Mki::Status status = toAclTensor(tensor, out);
    EXPECT_FALSE(status.Ok());
    EXPECT_EQ(out, nullptr);
    EXPECT_TRUE(MessageContains(status, OVERFLOW_MSG));
}

// 默认 stride 分支: 循环内不溢出但 storage size(stride[0]*shape[0]+offset)溢出, 与显式分支口径一致
TEST_F(TestToAclTensorNegative, DefaultStrideStorageOverflowRejected)
{
    // stride = {2^32, 1}, stride[0]*shape[0] = 2^64 溢出
    Mki::Tensor tensor = MakeTensor({4294967296LL, 4294967296LL});
    aclTensor* out = nullptr;
    Mki::Status status = toAclTensor(tensor, out);
    EXPECT_FALSE(status.Ok());
    EXPECT_EQ(out, nullptr);
    EXPECT_TRUE(MessageContains(status, OVERFLOW_MSG));
}

// stride.size() < shape.size() 补齐路径: 补齐循环乘法溢出同样被拦截(issue #886 补齐口径对齐)
TEST_F(TestToAclTensorNegative, PaddingStrideMulOverflowRejected)
{
    // 补齐后 i=1: stride[1] = shape[2]*stride[2] = 2^31 * 2^32 = 2^63 溢出
    Mki::Tensor tensor = MakeTensor({1, 1, 2147483648LL, 4294967296LL});
    aclTensor* out = nullptr;
    Mki::Status status = toAclTensor(tensor, out, {1});
    EXPECT_FALSE(status.Ok());
    EXPECT_EQ(out, nullptr);
    EXPECT_TRUE(MessageContains(status, OVERFLOW_MSG));
}

// 对照: 相同 storage size 溢出输入走显式 stride 分支(既有防护)与默认分支报错口径一致
TEST_F(TestToAclTensorNegative, ExplicitStrideOverflowMessageAligned)
{
    Mki::Tensor tensor = MakeTensor({4294967296LL, 4294967296LL});
    aclTensor* out = nullptr;
    Mki::Status status = toAclTensor(tensor, out, {4294967296LL, 1});
    EXPECT_FALSE(status.Ok());
    EXPECT_EQ(out, nullptr);
    EXPECT_TRUE(MessageContains(status, OVERFLOW_MSG));
}

// 正常路径回归锚点: 小 shape 默认 stride 成功创建且不报错
TEST_F(TestToAclTensorNegative, DefaultStrideNormalPathOk)
{
    Mki::Tensor tensor = MakeTensor({3, 4});
    aclTensor* out = nullptr;
    Mki::Status status = toAclTensor(tensor, out);
    ASSERT_TRUE(status.Ok());
    ASSERT_NE(out, nullptr);
    aclDestroyTensor(out);
}

TEST_F(TestToAclTensorNegative, ExplicitStrideEmptyShapeRejected)
{
    Mki::Tensor tensor = MakeTensor({});
    aclTensor* out = nullptr;
    Mki::Status status = toAclTensor(tensor, out, {1});
    EXPECT_FALSE(status.Ok());
    EXPECT_EQ(out, nullptr);
}

TEST_F(TestToAclTensorNegative, ExplicitStrideNonMonotonicStorageSpanOk)
{
    Mki::Tensor tensor = MakeTensor({5, 2});
    aclTensor* out = nullptr;
    Mki::Status status = toAclTensor(tensor, out, {1, 2});
    ASSERT_TRUE(status.Ok());
    ASSERT_NE(out, nullptr);
    aclDestroyTensor(out);
}
