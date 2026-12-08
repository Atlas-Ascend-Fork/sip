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
#include <memory>
#include "aclnn/acl_meta.h"
#include "blas_api.h"
#include "domain/rs_api.h"
#include "blasplan/BlasPlanCache.h"
#include "blasplan/BlasColwiseMulPlan.h"
#include "blasplan/BlasGemmBatchedPlan.h"
#include "params/complex_mat_dot.h"
#include "blas/complex_mat_dot/complex_mat_dot/tiling/complex_mat_dot_tiling.h"
#include "blas/complex_mat_dot/complex_mat_dot/tiling/complex_mat_dot_tiling_data.h"

namespace {
using namespace AsdSip;
constexpr auto INVALID = AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM;
constexpr auto SUCCESS = AsdSip::ErrorType::ACL_SUCCESS;
constexpr auto NORMAL = asdBlasOperation_t::ASDBLAS_OP_N;
constexpr auto TRANSPOSE = asdBlasOperation_t::ASDBLAS_OP_T;

class TestBlasBounds : public testing::Test {
protected:
    asdBlasHandle handle = nullptr;

    void SetUp() override { ASSERT_EQ(asdBlasCreate(handle), SUCCESS); }
    void TearDown() override { EXPECT_EQ(asdBlasDestroy(handle), SUCCESS); }
};

// Only metadata is needed. Each invalid input must be rejected before device access.
auto Shape(aclDataType dtype, int64_t rows, int64_t cols)
{
    const int64_t dims[] = {rows, cols};
    const int64_t strides[] = {cols, 1};
    static std::complex<float> placeholder{};
    return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(
        aclCreateTensor(dims, 2, dtype, strides, 0, ACL_FORMAT_ND, dims, 2, &placeholder), aclDestroyTensor);
}

TEST_F(TestBlasBounds, RejectInvalidCgemmPlanBeforeBinding)
{
    const auto invalidMode = static_cast<asdBlasOperation_t>(-1);
    EXPECT_EQ(asdBlasMakeCgemmPlan(handle, invalidMode, NORMAL, 4, 3, 2, 4, 2, 4), INVALID);
    EXPECT_EQ(asdBlasMakeCgemmPlan(handle, NORMAL, NORMAL, 4, 3, 0, 4, 2, 4), INVALID);
    EXPECT_EQ(asdBlasMakeCgemmPlan(handle, NORMAL, NORMAL, 4, 3, 2, 3, 2, 4), INVALID);
    EXPECT_EQ(asdBlasMakeCgemmPlan(handle, TRANSPOSE, NORMAL, 4, 3, 2, 1, 2, 4), INVALID);
    EXPECT_EQ(asdBlasMakeCgemmPlan(handle, NORMAL, NORMAL, 4, 3, 2, 4, 1, 4), INVALID);
    EXPECT_EQ(asdBlasMakeCgemmPlan(handle, NORMAL, TRANSPOSE, 4, 3, 2, 4, 2, 4), INVALID);
    EXPECT_EQ(asdBlasMakeCgemmPlan(handle, NORMAL, NORMAL, 4, 3, 2, 4, 2, 3), INVALID);
    EXPECT_EQ(asdBlasMakeCgemmPlan(handle, NORMAL, NORMAL, 4, 3, 2, INT64_MAX, 2, 4), INVALID);
    constexpr int64_t large = 1LL << 30;
    EXPECT_EQ(asdBlasMakeCgemmPlan(handle, NORMAL, NORMAL, large, 1, large, large, large, large), INVALID);
    EXPECT_FALSE(BlasPlanCache::doesPlanExist(handle));
}

TEST_F(TestBlasBounds, RejectOversizedInversePlansBeforeBinding)
{
    for (auto makePlan :
         {asdBlasMakeCmatinvBatchedPlan, asdBlasMakeHCmatinvBatchedPlan, asdBlasMakeSmatinvBatchedPlan}) {
        EXPECT_EQ(makePlan(handle, 257, 1), INVALID);
        EXPECT_EQ(makePlan(handle, 32, 3001), INVALID);
        EXPECT_FALSE(BlasPlanCache::doesPlanExist(handle));
    }
}

TEST_F(TestBlasBounds, RejectColwiseScalarCountOverflow)
{
    auto tensor = Shape(ACL_COMPLEX64, 1, 1);
    ASSERT_NE(tensor, nullptr);
    auto plan = std::make_unique<BlasColwiseMulPlan>();
    ASSERT_TRUE(BlasPlanCache::MakePlan(handle, plan.get()));
    plan.release();
    // Both dimensions fit. Expanding each complex value to two floats crosses UINT32_MAX.
    EXPECT_EQ(asdBlasColwiseMul(handle, 65536, 32768, tensor.get(), tensor.get(), tensor.get()), INVALID);
    EXPECT_EQ(asdBlasColwiseMul(handle, 65536, 32767, tensor.get(), tensor.get(), tensor.get()),
              AsdSip::ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
}

TEST_F(TestBlasBounds, RejectBatchedGemmByteOverflow)
{
    auto tensor = Shape(ACL_COMPLEX64, 1, 1);
    ASSERT_NE(tensor, nullptr);
    auto plan = std::make_unique<BlasCgemmBatchedPlan>();
    ASSERT_TRUE(BlasPlanCache::MakePlan(handle, plan.get()));
    plan.release();
    const int64_t batch = INT64_MAX / sizeof(std::complex<float>) + 1;
    EXPECT_EQ(asdBlasCgemmBatched(handle, NORMAL, NORMAL, 1, 1, 1, {1, 0}, tensor.get(), 1, tensor.get(), 1, {0, 0},
                                  tensor.get(), 1, batch),
              INVALID);
    EXPECT_EQ(asdBlasCgemmBatched(handle, NORMAL, NORMAL, 1, 1, 1, {1, 0}, nullptr, 1, tensor.get(), 1, {0, 0},
                                  tensor.get(), 1, 1),
              INVALID);
}

TEST(TestComplexMatDotBounds, RejectPerCoreOverflowDuringTiling)
{
    Mki::KernelInfo info;
    ASSERT_TRUE(info.AllocTilingHost(sizeof(ComplexMatDotTilingData)).Ok());
    Mki::LaunchParam param;
    param.SetParam(AsdSip::OpParam::ComplexMatDot{16, 16});
    ASSERT_EQ(ComplexMatDotTiling(param, info), SUCCESS);
    // Even at the maximum 40 vector cores, each core exceeds the 32-bit scalar count.
    param.SetParam(AsdSip::OpParam::ComplexMatDot{1U << 20, 1U << 20});
    EXPECT_EQ(ComplexMatDotTiling(param, info), INVALID);
    param.SetParam(AsdSip::OpParam::ComplexMatDot{UINT32_MAX, 1});
    EXPECT_EQ(ComplexMatDotTiling(param, info), INVALID);
}

TEST(TestRsInterpolationBySincGuard, RejectOversizedInputAndShortTable)
{
    constexpr int64_t tooLarge = static_cast<int64_t>(INT32_MAX) + 1;
    auto input = Shape(ACL_COMPLEX64, 1, 128);
    auto largeBatch = Shape(ACL_COMPLEX64, tooLarge, 128);
    auto longSignal = Shape(ACL_COMPLEX64, 1, tooLarge);
    auto table = Shape(ACL_FLOAT, 1, 10560);
    auto shortTable = Shape(ACL_FLOAT, 1, 10559);
    auto pos = Shape(ACL_INT32, 1, 16);
    auto index = Shape(ACL_INT16, 1, 16);
    auto output = Shape(ACL_COMPLEX64, 1, 16);
    ASSERT_TRUE(input && largeBatch && longSignal && table && shortTable && pos && index && output);
    auto run = [&](aclTensor* signal, aclTensor* coefficients) {
        return rsInterpolationBySinc(signal, coefficients, pos.get(), index.get(), output.get(), 16, 32, 16, nullptr,
                                     nullptr);
    };
    EXPECT_EQ(run(largeBatch.get(), table.get()), INVALID);
    EXPECT_EQ(run(longSignal.get(), table.get()), INVALID);
    EXPECT_EQ(run(input.get(), shortTable.get()), AsdSip::ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    // Keep the element count unchanged so only the shape check can reject these descriptors.
    pos = Shape(ACL_INT32, 2, 8);
    ASSERT_NE(pos, nullptr);
    EXPECT_EQ(run(input.get(), table.get()), AsdSip::ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    pos = Shape(ACL_INT32, 1, 16);
    index = Shape(ACL_INT16, 2, 8);
    ASSERT_TRUE(pos && index);
    EXPECT_EQ(run(input.get(), table.get()), AsdSip::ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    index = Shape(ACL_INT16, 1, 16);
    output = Shape(ACL_COMPLEX64, 2, 8);
    ASSERT_TRUE(index && output);
    EXPECT_EQ(run(input.get(), table.get()), AsdSip::ErrorType::ACL_ERROR_OP_OUTPUT_NOT_MATCH);
}
} // namespace
