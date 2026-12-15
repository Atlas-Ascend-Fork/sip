/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// rsDedispersion 入参守卫负向用例。
//
// 覆盖 nT 上界缺失问题：内核内时间索引 rel/end/start 按 int32 运算，nT > 2^30 时
// rel = t0 + off 会越过 INT32_MAX，属有符号溢出（UB）。修复后由公共 API 入口（与 tiling
// 侧各一处）显式拒绝。
//
// 全部用例只依赖张量元数据（形状/dtype/stride），校验发生在任何设备访问之前，
// 因此在 CI 环境无条件执行，不需要设备。

#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <vector>

#include "aclnn/acl_meta.h"
#include "domain/rs_api.h"

namespace {
using namespace AsdSip;

constexpr auto INVALID = AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM;
constexpr auto NOT_MATCH = AsdSip::ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
constexpr auto BAD_DTYPE = AsdSip::ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE;

// 仅元数据张量：不申请设备内存，用于"进入设备访问之前就应被拒绝"的负向用例。
class MetaTensor {
public:
    MetaTensor(std::vector<int64_t> dims, aclDataType dtype = ACL_FLOAT) : dims_(std::move(dims))
    {
        strides_.assign(dims_.size(), 1);
        for (int64_t i = static_cast<int64_t>(dims_.size()) - 2; i >= 0; --i) {
            strides_[static_cast<size_t>(i)] = dims_[static_cast<size_t>(i) + 1] * strides_[static_cast<size_t>(i) + 1];
        }
        tensor_ = aclCreateTensor(dims_.data(), dims_.size(), dtype, strides_.data(), 0, ACL_FORMAT_ND, dims_.data(),
                                  dims_.size(), &placeholder_);
    }
    ~MetaTensor()
    {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
        }
    }
    MetaTensor(const MetaTensor&) = delete;
    MetaTensor& operator=(const MetaTensor&) = delete;

    auto Get() const { return tensor_; }

private:
    std::vector<int64_t> dims_;
    std::vector<int64_t> strides_;
    float placeholder_ = 0.0f;
    aclTensor* tensor_ = nullptr;
};

} // namespace

TEST(TestRsDedispersionNegative, RejectNtOverInt32IndexBound)
{
    constexpr int64_t tooLargeNt = (static_cast<int64_t>(1) << 30) + 1;
    MetaTensor data({2, tooLargeNt}, ACL_FLOAT);
    MetaTensor freq({2}, ACL_FLOAT);
    MetaTensor dm({1}, ACL_FLOAT);
    MetaTensor out({1, tooLargeNt}, ACL_FLOAT);
    EXPECT_EQ(AsdSip::rsDedispersion(data.Get(), freq.Get(), dm.Get(), out.Get(), 1.0f, 1.0f, nullptr), INVALID);
}

TEST(TestRsDedispersionNegative, RejectNon2dData)
{
    MetaTensor data({8}, ACL_FLOAT);
    MetaTensor freq({1}, ACL_FLOAT);
    MetaTensor dm({1}, ACL_FLOAT);
    MetaTensor out({1, 1}, ACL_FLOAT);
    EXPECT_EQ(AsdSip::rsDedispersion(data.Get(), freq.Get(), dm.Get(), out.Get(), 1.0f, 1.0f, nullptr), NOT_MATCH);
}

TEST(TestRsDedispersionNegative, RejectUnsupportedDtype)
{
    MetaTensor data({2, 4}, ACL_FLOAT16);
    MetaTensor freq({2}, ACL_FLOAT);
    MetaTensor dm({2}, ACL_FLOAT);
    MetaTensor out({2, 4}, ACL_FLOAT);
    EXPECT_EQ(AsdSip::rsDedispersion(data.Get(), freq.Get(), dm.Get(), out.Get(), 1.0f, 1.0f, nullptr), BAD_DTYPE);
}

TEST(TestRsDedispersionNegative, RejectFreqNumelMismatch)
{
    MetaTensor data({4, 8}, ACL_FLOAT);
    MetaTensor freq({3}, ACL_FLOAT); // 应为 4
    MetaTensor dm({2}, ACL_FLOAT);
    MetaTensor out({2, 8}, ACL_FLOAT);
    EXPECT_EQ(AsdSip::rsDedispersion(data.Get(), freq.Get(), dm.Get(), out.Get(), 1.0f, 1.0f, nullptr), NOT_MATCH);
}

TEST(TestRsDedispersionNegative, RejectOutShapeMismatch)
{
    MetaTensor data({4, 8}, ACL_FLOAT);
    MetaTensor freq({4}, ACL_FLOAT);
    MetaTensor dm({2}, ACL_FLOAT);
    MetaTensor out({3, 8}, ACL_FLOAT); // 应为 (2, 8)
    EXPECT_EQ(AsdSip::rsDedispersion(data.Get(), freq.Get(), dm.Get(), out.Get(), 1.0f, 1.0f, nullptr), NOT_MATCH);
}

TEST(TestRsDedispersionNegative, RejectNonPositiveOrNonFiniteTimeReso)
{
    MetaTensor data({2, 4}, ACL_FLOAT);
    MetaTensor freq({2}, ACL_FLOAT);
    MetaTensor dm({1}, ACL_FLOAT);
    MetaTensor out({1, 4}, ACL_FLOAT);

    EXPECT_EQ(AsdSip::rsDedispersion(data.Get(), freq.Get(), dm.Get(), out.Get(), 0.0f, 1.0f, nullptr), NOT_MATCH);
    EXPECT_EQ(AsdSip::rsDedispersion(data.Get(), freq.Get(), dm.Get(), out.Get(), -1.0f, 1.0f, nullptr), NOT_MATCH);
    EXPECT_EQ(AsdSip::rsDedispersion(data.Get(), freq.Get(), dm.Get(), out.Get(),
                                     std::numeric_limits<float>::quiet_NaN(), 1.0f, nullptr),
              NOT_MATCH);
}
