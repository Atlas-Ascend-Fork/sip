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
#include <stdexcept>
#include <utility>
#include "utils/the_tensor.h"

// TheTensor 移动赋值负向用例（issue #595）：修复前 t = std::move(t) 会先 delete[]
// 自身缓冲区，再把已置空的 data_ 写回自身，size_ 残留原值，随后访问 t[0] 直接段错误；
// 修复后入口自赋值早退，对象保持原状态。纯宿主侧头文件用例，无需设备环境。

TEST(TestTheTensorNegative, TestMoveAssignSelfAssignment)
{
    wten::TheTensor<float> tensor({4});
    for (size_t i = 0; i < tensor.size(); i++) {
        tensor[i] = static_cast<float>(i);
    }
    float* originData = tensor.data();

    tensor = std::move(tensor);

    EXPECT_EQ(tensor.size(), 4U);
    EXPECT_EQ(tensor.data(), originData);
    EXPECT_EQ(tensor[0], 0.0f);
    EXPECT_EQ(tensor[3], 3.0f);
}

TEST(TestTheTensorNegative, TestMoveAssignTransferAndSourceReset)
{
    wten::TheTensor<float> src({4});
    for (size_t i = 0; i < src.size(); i++) {
        src[i] = static_cast<float>(i) + 1.0f;
    }
    wten::TheTensor<float> dst({1});

    dst = std::move(src);

    EXPECT_EQ(dst.size(), 4U);
    EXPECT_EQ(dst[0], 1.0f);
    EXPECT_EQ(dst[3], 4.0f);
    EXPECT_EQ(src.data(), nullptr);
    EXPECT_EQ(src.size(), 0U);
}

TEST(TestTheTensorNegative, TestMoveCtorThenMoveAssignChain)
{
    // 移动构造后再移动赋值的链式回归（!516 检视意见）：移动构造移出状态若不自洽
    // （data_==nullptr 而 size_ 残留原值），stale size_ 会经移动赋值抄进新对象，
    // 与本 issue 要修的缺陷同型；两条转移路径的移出状态必须一致。
    wten::TheTensor<float> a({4});
    for (size_t i = 0; i < a.size(); i++) {
        a[i] = static_cast<float>(i);
    }
    wten::TheTensor<float> b(std::move(a));
    EXPECT_EQ(a.data(), nullptr);
    EXPECT_EQ(a.size(), 0U);
    EXPECT_EQ(b.size(), 4U);
    EXPECT_EQ(b[0], 0.0f);

    wten::TheTensor<float> c({1});
    c = std::move(b);
    EXPECT_EQ(c.size(), 4U);
    EXPECT_EQ(c[0], 0.0f);
    EXPECT_EQ(c[3], 3.0f);
    EXPECT_EQ(b.data(), nullptr);
    EXPECT_EQ(b.size(), 0U);
}

TEST(TestTheTensorNegative, TestConstructorRejectsNegativeDimensions)
{
    auto construct_invalid = [] { return wten::TheTensor<float>(std::vector<int64_t>{-1, -1}); };
    EXPECT_THROW(construct_invalid(), std::invalid_argument);
}

TEST(TestTheTensorNegative, TestReshapeRejectsNegativeDimensions)
{
    wten::TheTensor<float> tensor({4});
    const std::vector<int64_t> invalid_shape{-1, -1};

    EXPECT_THROW(tensor.reshape(invalid_shape), std::invalid_argument);
    EXPECT_EQ(tensor.size(), 4U);
    EXPECT_EQ(tensor.shape()[0], 4);
}
