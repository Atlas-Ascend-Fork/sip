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

// issue #771 AIV 尾块回归：40 核均分下每核尾块 remainNum ∈ [16384, 23039] 时，
// CopyInPad 的 DataCopyExtParams.blockLen（dataCount*4）超 uint16 上限截断，
// 尾段元素未参与平方和归约且混入 UB 残留，nrm2 静默出错；修复后尾块先按
// maxCopyPadNum 拆一次非 pad 拷入（对齐 sasum_aiv.h 守卫）。
// golden 为宿主侧双精度均方根，容差口径与 test_snrm2_multi_core.cpp 一致。

namespace {
constexpr double LT_RTOL = 1e-2;

uint32_t Nrm2LtNextRand(uint32_t& state)
{
    state = state * 1664525u + 1013904223u;
    return state;
}

float Nrm2LtRandNorm(uint32_t& state) { return static_cast<float>(Nrm2LtNextRand(state) % 20001) / 10000.0f - 1.0f; }
} // namespace

static void RunSnrm2LargeTail(int64_t n, uint32_t seed)
{
    TensorContext tensorContext;
    int64_t incx = 1;

    MkiRtStream stream = OpTestInit(0);

    aclTensor* aclInputX = nullptr;
    aclTensor* aclResult = nullptr;
    void* inputXDeviceAddr = nullptr;
    void* resultDeviceAddr = nullptr;

    std::vector<float> inputXHostData(n);
    uint32_t lcg = seed;
    double golden = 0.0;
    for (int64_t i = 0; i < n; i++) {
        inputXHostData[i] = Nrm2LtRandNorm(lcg);
        golden += static_cast<double>(inputXHostData[i]) * inputXHostData[i];
    }
    golden = std::sqrt(golden);

    std::vector<float> resultHostData(1, 0.0f);
    std::vector<int64_t> xShape = {n};
    std::vector<int64_t> resultShape = {1};

    auto ret = CreateAclTensor(inputXHostData, xShape, &inputXDeviceAddr, aclDataType::ACL_FLOAT, &aclInputX);
    ASSERT_EQ(ret, 0);
    ret = CreateAclTensor(resultHostData, resultShape, &resultDeviceAddr, aclDataType::ACL_FLOAT, &aclResult);
    ASSERT_EQ(ret, 0);

    asdBlasHandle handle;
    AspbStatus blasStatus = asdBlasCreate(handle);
    ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);

    blasStatus = asdBlasMakeNrm2Plan(handle);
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

    blasStatus = asdBlasSnrm2(handle, n, aclInputX, incx, aclResult);
    ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);

    blasStatus = asdBlasSynchronize(handle);
    ASSERT_EQ(blasStatus, AsdSip::ErrorType::ACL_SUCCESS);

    asdBlasDestroy(handle);

    ret = aclrtMemcpy(resultHostData.data(), sizeof(float), resultDeviceAddr, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    ASSERT_EQ(ret, ::ACL_SUCCESS);

    aclDestroyTensor(aclInputX);
    aclDestroyTensor(aclResult);
    aclrtFree(inputXDeviceAddr);
    aclrtFree(resultDeviceAddr);
    if (workSize > 0) {
        aclrtFree(workspaceAddr);
    }

    OpTestEnd(0, tensorContext, stream);

    double actual = static_cast<double>(resultHostData[0]);
    double relErr = std::fabs(actual - golden) / (std::fabs(golden) + 1e-10);
    std::cout << "[NRM2-LT] n=" << n << " golden=" << golden << " actual=" << actual << " relErr=" << relErr
              << std::endl;
    ASSERT_LT(relErr, LT_RTOL) << "snrm2 large-tail mismatch at n=" << n;
}

// 40 核均分 n=655680：每核 calNum=16392，尾块落入截断区间 [16384, 23039]
TEST(TestBlasSnrm2LargeTail, TestSnrm2LargeTailCase0) { RunSnrm2LargeTail(655680, 56789u); }
