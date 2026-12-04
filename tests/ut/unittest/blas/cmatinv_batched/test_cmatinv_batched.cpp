/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// asdBlasCmatinvBatched 负向校验用例（issue #138）：
// lda/lda_inv 非法（<=0 或 != n）时应返回 ACL_ERROR_INVALID_PARAM，而非静默按连续布局计算
//
// issue #597 负向校验用例：
// make*Plan（n>=32 走 CgetriBatched 路径；smatinv 实数路径复用同一 BlasCgetriBatchedPlan）
// 中 CreateTensor 含按合法上限（n=256、batchSize=3000）计算约 3.5GB（real32 约 1.7GB）的
// host 侧大块分配，宿主内存不足时抛出 std::bad_alloc；修复前异常沿无 try/catch 的导出 API
// 穿透导致宿主 std::terminate，修复后应返回 ACL_ERROR_INTERNAL_ERROR，plan 被 MarkFailed，
// handle 可安全销毁重建。
// 触发方式：将进程 RLIMIT_AS 压至「当前用量 + 1.5GB」（远小于大块分配请求），大块
// std::vector 分配确定性抛出 bad_alloc，其余小分配不受影响；用例退出前恢复原上限。

#include <gtest/gtest.h>
#include <complex>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/resource.h>
#include "test_common.h"
#include "mki/utils/status/status.h"
#include "mki/utils/log/log.h"
#include "test_util/float_util.h"
#include "test_util/util.cpp"
#include "blas_api.h"
#include "acl/acl.h"
#include "aclnn/acl_meta.h"

using namespace AsdSip;
using namespace Mki;

namespace {

// 读取当前进程虚拟内存用量（kB），作为 RLIMIT_AS 收紧的基准，保证小分配不受影响
static long ReadVmSizeKb()
{
    std::ifstream statusFile("/proc/self/status");
    std::string line;
    while (std::getline(statusFile, line)) {
        if (line.rfind("VmSize:", 0) == 0) {
            return std::atol(line.c_str() + strlen("VmSize:"));
        }
    }
    return -1;
}

// RLIMIT_AS 收紧守卫：构造时压低上限，析构时无条件恢复，异常路径也不泄漏
class RlimitAsGuard {
public:
    bool Tighten(long vmSizeKb, long headroomKb)
    {
        struct rlimit cur {};
        if (getrlimit(RLIMIT_AS, &cur) != 0) {
            return false;
        }
        old_ = cur;
        rlim_t limit = static_cast<rlim_t>(vmSizeKb + headroomKb) * 1024UL;
        if (old_.rlim_max != RLIM_INFINITY && limit > old_.rlim_max) {
            return false;
        }
        struct rlimit next {
            limit, old_.rlim_max
        };
        if (setrlimit(RLIMIT_AS, &next) != 0) {
            return false;
        }
        tightened_ = true;
        return true;
    }

    ~RlimitAsGuard()
    {
        if (tightened_) {
            setrlimit(RLIMIT_AS, &old_);
        }
    }

private:
    struct rlimit old_ {};
    bool tightened_ = false;
};

// issue #138：lda<=0 / lda_inv<=0 / lda!=n 均应返回 ACL_ERROR_INVALID_PARAM
TEST(TestBlasCmatinvBatchedNegative, LdaValidation)
{
    int deviceId = 0;
    MkiRtStream stream = OpTestInit(deviceId);

    const int64_t n = 4;
    const int64_t batchSize = 2;
    std::vector<std::complex<float>> aHost(batchSize * n * n, {1.0f, 0.0f});
    std::vector<std::complex<float>> ainvHost(batchSize * n * n, {0.0f, 0.0f});
    aclTensor* aclA = nullptr;
    aclTensor* aclAinv = nullptr;
    void* aAddr = nullptr;
    void* ainvAddr = nullptr;
    ASSERT_EQ(CreateAclTensor(aHost, std::vector<int64_t>{batchSize, n, n}, &aAddr, aclDataType::ACL_COMPLEX64, &aclA),
              0);
    ASSERT_EQ(CreateAclTensor(ainvHost, std::vector<int64_t>{batchSize, n, n}, &ainvAddr, aclDataType::ACL_COMPLEX64,
                              &aclAinv),
              0);

    asdBlasHandle handle;
    ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeCmatinvBatchedPlan(handle, n, batchSize), AsdSip::ErrorType::ACL_SUCCESS);

    // lda <= 0
    EXPECT_EQ(asdBlasCmatinvBatched(handle, n, aclA, 0, aclAinv, n, nullptr, batchSize),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    // lda_inv <= 0
    EXPECT_EQ(asdBlasCmatinvBatched(handle, n, aclA, n, aclAinv, -1, nullptr, batchSize),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    // lda != n
    EXPECT_EQ(asdBlasCmatinvBatched(handle, n, aclA, 2 * n, aclAinv, 2 * n, nullptr, batchSize),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    asdBlasDestroy(handle);

    // asdBlasHCmatinvBatched 必须拒绝非 ACL_COMPLEX32（如 ACL_COMPLEX64）输入张量
    asdBlasHandle handleHc;
    ASSERT_EQ(asdBlasCreate(handleHc), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeHCmatinvBatchedPlan(handleHc, n, batchSize), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdBlasHCmatinvBatched(handleHc, n, aclA, n, aclAinv, n, nullptr, batchSize),
              AsdSip::ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    asdBlasDestroy(handleHc);

    aclDestroyTensor(aclA);
    aclDestroyTensor(aclAinv);
    aclrtFree(aAddr);
    aclrtFree(ainvAddr);

    TensorContext context;
    OpTestEnd(deviceId, context, stream);
}

// issue #597：n>=32（CgetriBatched 路径）make plan 在 host 内存不足时不得穿透异常，
// 应返回 ACL_ERROR_INTERNAL_ERROR，plan 被 MarkFailed，handle 可安全销毁重建
TEST(TestBlasCmatinvBatchedNegative, MakePlanExceptionReturnsError)
{
    int deviceId = 0;
    MkiRtStream stream = OpTestInit(deviceId);

    {
        long vmSizeKb = ReadVmSizeKb();
        if (vmSizeKb < 0) {
            TensorContext skipContext;
            OpTestEnd(deviceId, skipContext, stream);
            GTEST_SKIP() << "cannot read VmSize from /proc/self/status, skip rlimit-based case";
        }
        RlimitAsGuard guard;
        // 头 room 1.5GB：远小于大块分配请求（复数 3.5GB / real32 约 1.7GB），大块
        // std::vector 分配确定性抛出 bad_alloc；又远大于 make plan 过程中的其余小分配
        if (!guard.Tighten(vmSizeKb, 1536L * 1024L)) {
            TensorContext skipContext;
            OpTestEnd(deviceId, skipContext, stream);
            GTEST_SKIP() << "setrlimit RLIMIT_AS unavailable, skip rlimit-based case";
        }

        // asdBlasMakeCmatinvBatchedPlan（COMPLEX64）/ asdBlasMakeHCmatinvBatchedPlan（COMPLEX32）
        // 在 n>=32 时均走 makeCgetriBatchedPlan，两条导出 API 逐一覆盖
        asdBlasHandle handle = nullptr;
        ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
        EXPECT_EQ(asdBlasMakeCmatinvBatchedPlan(handle, 256, 3000), AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR);
        // 异常路径上 plan 已 MarkFailed，handle 必须仍可安全销毁
        ASSERT_EQ(asdBlasDestroy(handle), AsdSip::ErrorType::ACL_SUCCESS);

        asdBlasHandle handleHc = nullptr;
        ASSERT_EQ(asdBlasCreate(handleHc), AsdSip::ErrorType::ACL_SUCCESS);
        EXPECT_EQ(asdBlasMakeHCmatinvBatchedPlan(handleHc, 256, 3000), AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR);
        ASSERT_EQ(asdBlasDestroy(handleHc), AsdSip::ErrorType::ACL_SUCCESS);

        // 实数路径 asdBlasMakeSmatinvBatchedPlan（n>=32 复用 BlasCgetriBatchedPlan）同一异常契约
        asdBlasHandle handleS = nullptr;
        ASSERT_EQ(asdBlasCreate(handleS), AsdSip::ErrorType::ACL_SUCCESS);
        EXPECT_EQ(asdBlasMakeSmatinvBatchedPlan(handleS, 256, 3000), AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR);
        ASSERT_EQ(asdBlasDestroy(handleS), AsdSip::ErrorType::ACL_SUCCESS);
    } // RlimitAsGuard 析构恢复原上限

    // 恢复上限后新 handle 用小规模参数（n<32 路径）重建应恢复正常
    asdBlasHandle handle2;
    ASSERT_EQ(asdBlasCreate(handle2), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdBlasMakeCmatinvBatchedPlan(handle2, 16, 2), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasDestroy(handle2), AsdSip::ErrorType::ACL_SUCCESS);

    TensorContext context;
    OpTestEnd(deviceId, context, stream);
}

} // namespace
