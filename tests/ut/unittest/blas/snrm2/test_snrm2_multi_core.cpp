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

// issue #730 多核路径回归：mix 模式下超出 [0, useCoreNum) 槽位的 AIV 上下文守卫。
// useCoreNum = ceil(n/8)（n 小时）或 40（n 大时），覆盖单核/多核不满载/满载多块三档；
// golden 为宿主侧双精度均方根，相对误差容限按 float 累积舍入取 1e-2。

namespace {
constexpr double MC_RTOL = 1e-2;

uint32_t McNextRand(uint32_t& state)
{
    state = state * 1664525u + 1013904223u;
    return state;
}

float McRandNorm(uint32_t& state) { return static_cast<float>(McNextRand(state) % 20001) / 10000.0f - 1.0f; }
} // namespace

static void RunSnrm2MultiCore(int64_t n, uint32_t seed)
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
        inputXHostData[i] = McRandNorm(lcg);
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
    std::cout << "[MC] n=" << n << " golden=" << golden << " actual=" << actual << " relErr=" << relErr << std::endl;
    ASSERT_LT(relErr, MC_RTOL) << "snrm2 multi-core mismatch at n=" << n;
}

// 单核（useCoreNum=1）
TEST(TestBlasSnrm2MultiCore, TestSnrm2MultiCoreCase0) { RunSnrm2MultiCore(8, 12345u); }

// 多核不满载（useCoreNum=32 < 40）
TEST(TestBlasSnrm2MultiCore, TestSnrm2MultiCoreCase1) { RunSnrm2MultiCore(256, 23456u); }

// 多核满载多块（useCoreNum=40，单核多轮）
TEST(TestBlasSnrm2MultiCore, TestSnrm2MultiCoreCase2) { RunSnrm2MultiCore(4096, 34567u); }
