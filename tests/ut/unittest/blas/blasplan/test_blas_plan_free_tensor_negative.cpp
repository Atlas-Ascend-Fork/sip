/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// blasplan FreeTensor 判空守卫负向用例（issue #717）：CreateTensor 中途失败早退时
// aclTensor* 成员保持 nullptr，plan 析构链 ~Plan → DestroyPlanData → FreeTensor
// 会以 nullptr 调 aclDestroyTensor，依赖 ACL 内部对 nullptr 的容错行为属未定义契约。
// 直接构造未执行 CreateTensor 的 plan（成员恰为 nullptr 的失败路径等价形态）后调用
// FreeTensor/析构：修复前以 nullptr 调 aclDestroyTensor，修复后判空跳过并返回成功。

#include <gtest/gtest.h>
#include "mki/utils/status/status.h"
#include "blasplan/BlasGemmBatchedPlan.h"

using namespace AsdSip;

TEST(TestBlasPlanFreeTensorNegative, FreeTensorWithoutCreateTensorIsSafe)
{
    BlasHCgemmBatchedPlan planH;
    ASSERT_EQ(planH.gatherOffsets, nullptr);
    EXPECT_EQ(planH.FreeTensor(), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(planH.gatherOffsets, nullptr);

    BlasCgemmBatchedPlan planC;
    ASSERT_EQ(planC.gatherOffsets, nullptr);
    EXPECT_EQ(planC.FreeTensor(), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(planC.gatherOffsets, nullptr);
}

TEST(TestBlasPlanFreeTensorNegative, DestructorWithoutCreateTensorIsSafe)
{
    {
        BlasHCgemmBatchedPlan planH;
        ASSERT_EQ(planH.gatherOffsets, nullptr);
    }
    {
        BlasCgemmBatchedPlan planC;
        ASSERT_EQ(planC.gatherOffsets, nullptr);
    }
    SUCCEED() << "destroy plans without CreateTensor does not pass nullptr to aclDestroyTensor";
}
