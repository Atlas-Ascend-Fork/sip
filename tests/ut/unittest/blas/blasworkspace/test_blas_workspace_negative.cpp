/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// BLAS workspace 查询-绑定门禁负向用例（issue #716）：跳过 asdBlasGetWorkspaceSize 直接
// asdBlasSetWorkspace 绑定工作区，需求量未记录，执行期 kernel 按 tiling 声明的 scratch
// 尺寸写入用户缓冲无任何拦截，过小缓冲静默越界破坏相邻显存；修复后绑定返回
// ACL_ERROR_INVALID_PARAM。说明：asdBlasSetWorkspace 仅接收指针、无尺寸入参，
// "绑定小于需求量缓冲"场景在现有 C API 下无法主机侧识别，能落地的是查询-绑定门禁
// （仓内 FFT 侧 #195/#486 已沉淀同款结论），该子项需 API 演进（SetWorkspace 增加
// 尺寸入参）才能完整落地，详见 PR 说明。

#include <gtest/gtest.h>
#include "test_common.h"
#include "mki/utils/status/status.h"
#include "test_util/float_util.h"
#include "test_util/util.cpp"
#include "blas_api.h"
#include "acl/acl.h"

using namespace AsdSip;
using namespace Mki;

// 跳过 GetWorkspaceSize 直接 SetWorkspace：需求量未记录，修复前静默放行
TEST(TestBlasWorkspaceGuard, CApiSetWorkspaceRejectUnqueriedSize)
{
    int deviceId = 0;
    MkiRtStream stream = OpTestInit(deviceId);

    asdBlasHandle handle;
    ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeCopyPlan(handle), AsdSip::ErrorType::ACL_SUCCESS);

    // 故意跳过 asdBlasGetWorkspaceSize，直接绑定一块小缓冲
    void* smallWorkspace = nullptr;
    ASSERT_EQ(aclrtMalloc(&smallWorkspace, 64, ACL_MEM_MALLOC_HUGE_FIRST), ::ACL_SUCCESS);
    EXPECT_EQ(asdBlasSetWorkspace(handle, smallWorkspace), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    // 先查询需求量再绑定：契约路径放行
    size_t workSize = 0;
    ASSERT_EQ(asdBlasGetWorkspaceSize(handle, workSize), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasSetWorkspace(handle, smallWorkspace), AsdSip::ErrorType::ACL_SUCCESS);

    asdBlasDestroy(handle);
    aclrtFree(smallWorkspace);
    TensorContext context;
    OpTestEnd(deviceId, context, stream);
}
