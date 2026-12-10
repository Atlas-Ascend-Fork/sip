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
#include <cmath>
#include <iostream>
#include <vector>
#include "test_common.h"
#include "mki/utils/log/log.h"
#include "test_util/util.cpp"
#include "blas_api.h"
#include "utils/mem_base_inner.h"
using namespace AsdSip;
using namespace Mki;

// issue #770 AIV 尾块回归：40 核均分下每核尾块 remainNum ∈ [16384, 23039] 时，
// SingleIterationAligned 的 DataCopyExtParams.blockLen（dataCount*4）超 uint16 上限截断，
// 拷贝静默出错；修复后尾块先按 maxCopyPadNum 拆一次非 pad 拷贝（对齐 sasum_aiv.h 守卫）。
// golden 为宿主侧输入副本，输出要求位级一致。

namespace {
uint32_t ScopyLtNextRand(uint32_t& state)
{
    state = state * 1664525u + 1013904223u;
    return state;
}

float ScopyLtRandNorm(uint32_t& state) { return static_cast<float>(ScopyLtNextRand(state) % 20001) / 10000.0f - 1.0f; }
} // namespace

static void RunScopyLargeTail(int64_t n, uint32_t seed)
{
    TensorContext tensorContext;
    int64_t incx = 1;
    int64_t incy = 1;

    MkiRtStream stream = OpTestInit(0);

    aclTensor* aclInputX = nullptr;
    aclTensor* aclOutput = nullptr;
    void* inputXDeviceAddr = nullptr;
    void* outputDeviceAddr = nullptr;

    std::vector<float> inputXHostData(n);
    uint32_t lcg = seed;
    for (int64_t i = 0; i < n; i++) {
        inputXHostData[i] = ScopyLtRandNorm(lcg);
    }

    std::vector<float> outputHostData(n, 0.0f);
    std::vector<int64_t> shape = {n};

    auto ret = CreateAclTensor(inputXHostData, shape, &inputXDeviceAddr, aclDataType::ACL_FLOAT, &aclInputX);
    ASSERT_EQ(ret, 0);
    ret = CreateAclTensor(outputHostData, shape, &outputDeviceAddr, aclDataType::ACL_FLOAT, &aclOutput);
    ASSERT_EQ(ret, 0);

    asdBlasHandle handle;
    AspbStatus blasStatus = asdBlasCreate(handle);
    ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);

    blasStatus = asdBlasMakeCopyPlan(handle);
    ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);

    size_t workSize = 0;
    blasStatus = asdBlasGetWorkspaceSize(handle, workSize);
    ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);

    void* workspaceAddr = nullptr;
    if (workSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, static_cast<int64_t>(workSize), ACL_MEM_MALLOC_HUGE_FIRST);
        ASSERT_EQ(ret, ::ACL_SUCCESS);
        blasStatus = asdBlasSetWorkspace(handle, workspaceAddr);
        ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);
    }

    aclrtStream aclStream = static_cast<aclrtStream>(stream);
    blasStatus = asdBlasSetStream(handle, aclStream);
    ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);

    blasStatus = asdBlasScopy(handle, n, aclInputX, incx, aclOutput, incy);
    ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);

    blasStatus = asdBlasSynchronize(handle);
    ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);

    asdBlasDestroy(handle);

    ret = aclrtMemcpy(outputHostData.data(), n * sizeof(float), outputDeviceAddr, n * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    ASSERT_EQ(ret, ::ACL_SUCCESS);

    aclDestroyTensor(aclInputX);
    aclDestroyTensor(aclOutput);
    aclrtFree(inputXDeviceAddr);
    aclrtFree(outputDeviceAddr);
    if (workSize > 0) {
        aclrtFree(workspaceAddr);
    }

    OpTestEnd(0, tensorContext, stream);

    size_t mismatch = 0;
    for (int64_t i = 0; i < n; i++) {
        if (outputHostData[i] != inputXHostData[i]) {
            mismatch++;
        }
    }
    std::cout << "[SCOPY-LT] n=" << n << " mismatch=" << mismatch << std::endl;
    ASSERT_EQ(mismatch, (size_t)0) << "scopy large-tail mismatch at n=" << n;
}

// 40 核均分 n=655680：每核 calNum=16392，尾块落入截断区间 [16384, 23039]
TEST(TestBlasScopyLargeTail, TestScopyLargeTailCase0) { RunScopyLargeTail(655680, 45678u); }
