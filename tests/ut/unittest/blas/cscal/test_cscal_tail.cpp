/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// asdBlasCscal 尾块正向校验（issue #725）：cscal.cce 原把尾块余量上取整到 4 复数，
// n 非 4 倍数时尾核搬入/写回越出 x 末尾最多 3 个复数；修复后尾块用真实余量 + DataCopyPad
// 按字节精确收尾。n=3/5/13 覆盖尾核路径，n=8 覆盖对齐路径回归，n=261/12289 覆盖
// ping-pong 与多轮分段的非对齐尾块路径。

#include <gtest/gtest.h>
#include <complex>
#include <vector>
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

constexpr double kRelTol = 1e-5;

std::complex<float> TestValue(int64_t idx)
{
    float re = 0.5f + static_cast<float>((idx * 7) % 15) / 16.0f;
    float im = -0.25f + static_cast<float>((idx * 5) % 11) / 8.0f;
    return {re, im};
}

struct CscalTestGuard {
    explicit CscalTestGuard(MkiRtStream s) : stream(s) {}
    ~CscalTestGuard()
    {
        if (handleCreated) {
            (void)asdBlasDestroy(handle);
        }
        if (aclX != nullptr) {
            (void)aclDestroyTensor(aclX);
        }
        if (xAddr != nullptr) {
            (void)aclrtFree(xAddr);
        }
        TensorContext context;
        OpTestEnd(0, context, stream);
    }

    MkiRtStream stream;
    aclTensor* aclX = nullptr;
    void* xAddr = nullptr;
    asdBlasHandle handle;
    bool handleCreated = false;
};

void RunCscalCase(int64_t n)
{
    CscalTestGuard guard(OpTestInit(0));

    std::vector<std::complex<float>> xHost(n);
    for (int64_t i = 0; i < n; i++) {
        xHost[i] = TestValue(i);
    }
    const std::complex<float> alpha(1.5f, -0.5f);

    ASSERT_EQ(CreateAclTensor(xHost, std::vector<int64_t>{n}, &guard.xAddr, aclDataType::ACL_COMPLEX64, &guard.aclX),
              0);

    ASSERT_EQ(asdBlasCreate(guard.handle), AsdSip::ErrorType::ACL_SUCCESS);
    guard.handleCreated = true;
    ASSERT_EQ(asdBlasMakeCalPlan(guard.handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasSetStream(guard.handle, static_cast<aclrtStream>(guard.stream)), AsdSip::ErrorType::ACL_SUCCESS);

    ASSERT_EQ(asdBlasCscal(guard.handle, n, alpha, guard.aclX, 1), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasSynchronize(guard.handle), AsdSip::ErrorType::ACL_SUCCESS);
    guard.handleCreated = false;
    ASSERT_EQ(asdBlasDestroy(guard.handle), AsdSip::ErrorType::ACL_SUCCESS);

    std::vector<std::complex<float>> xOut(n, {0.0f, 0.0f});
    size_t xBytes = static_cast<size_t>(n) * sizeof(std::complex<float>);
    ASSERT_EQ(aclrtMemcpy(xOut.data(), xBytes, guard.xAddr, xBytes, ACL_MEMCPY_DEVICE_TO_HOST), ::ACL_SUCCESS);

    for (int64_t i = 0; i < n; i++) {
        std::complex<double> golden = std::complex<double>(alpha.real(), alpha.imag()) *
                                      std::complex<double>(TestValue(i).real(), TestValue(i).imag());
        std::complex<double> actual(xOut[i].real(), xOut[i].imag());
        double rel = std::abs(actual - golden) / (std::abs(golden) + 1e-10);
        EXPECT_LT(rel, kRelTol) << "n=" << n << " x[" << i << "]";
    }
}

} // namespace

// 尾核路径：n 非 4 倍数时尾块 element_count 为真实余量，结果正确且不越界
TEST(TestBlasCscalTail, TailCountsGolden) { RunCscalCase(3); }

TEST(TestBlasCscalTail, TailCount5Golden) { RunCscalCase(5); }

TEST(TestBlasCscalTail, TailCount13Golden) { RunCscalCase(13); }

// 对齐路径回归：n 为 4 倍数时行为与修复前一致
TEST(TestBlasCscalTail, AlignedCountGolden) { RunCscalCase(8); }

// ping-pong 分段的非对齐尾块路径
TEST(TestBlasCscalTail, PingPongTailGolden) { RunCscalCase(261); }

// 多轮分段（超过单次 UB 处理量两倍）的非对齐尾块路径
TEST(TestBlasCscalTail, MultiRoundTailGolden) { RunCscalCase(12289); }
