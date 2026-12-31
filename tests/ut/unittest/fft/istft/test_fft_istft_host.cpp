/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// istft host 侧回归用例（issue #589）：istft 的 4 个设备执行用例因 CI 镜像 aicpu 环境
// 不配套（libcpu_kernels.so 加载失败）长期 GTEST_SKIP，链路 host 侧逻辑（参数校验、
// 计划构建、期望输出长度推导）回归零防护。本文件覆盖不触发设备 kernel 执行的
// MakePlan/GetWorkspaceSize/Exec 入口校验路径，在 CI 环境无条件执行：
// - asdFftIstftMakePlan 参数校验负向（dtype/维度/nFrames/hop/winLength/nFft 上界/频率维匹配）
// - 合法参数计划构建正向与 nFft=1499 边界（#157 口径：nFft < 1500 严格小于）
// - asdFftExecIstft 的 window/output 张量校验负向与未建计划句柄拒绝
//   （校验失败在进入设备执行前返回，不触发 aicpu kernel 加载）

#include <gtest/gtest.h>
#include <complex>
#include <limits>
#include <vector>
#include "test_common.h"
#include "mki/utils/status/status.h"
#include "mki/utils/log/log.h"
#include "test_util/float_util.h"
#include "test_util/util.cpp"
#include "ops.h"
#include "fft_api.h"
#include "acl/acl.h"
#include "aclnn/acl_meta.h"

using namespace AsdSip;
using namespace Mki;

namespace {

void DestroyAclTensorWithAddr(aclTensor* tensor, void* addr)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
    }
    if (addr != nullptr) {
        aclrtFree(addr);
    }
}

aclTensor* MakeInputTensor(int64_t batch, int64_t nFft, int64_t frames, aclDataType dtype, void** deviceAddr)
{
    int64_t elems = batch * nFft * frames;
    aclTensor* t = nullptr;
    if (dtype == aclDataType::ACL_COMPLEX64) {
        std::vector<std::complex<float>> host(static_cast<size_t>(elems), {1.0f, 0.5f});
        if (CreateAclTensor(host, {batch, nFft, frames}, deviceAddr, dtype, &t) != 0) {
            return nullptr;
        }
        return t;
    }
    std::vector<float> host(static_cast<size_t>(elems), 1.0f);
    if (CreateAclTensor(host, {batch, nFft, frames}, deviceAddr, dtype, &t) != 0) {
        return nullptr;
    }
    return t;
}

aclTensor* MakeWindowTensor(int64_t windowLen, aclDataType dtype, void** deviceAddr)
{
    aclTensor* t = nullptr;
    if (dtype == aclDataType::ACL_FLOAT) {
        std::vector<float> host(static_cast<size_t>(windowLen), 0.5f);
        if (CreateAclTensor(host, {windowLen}, deviceAddr, dtype, &t) != 0) {
            return nullptr;
        }
        return t;
    }
    std::vector<int32_t> host(static_cast<size_t>(windowLen), 1);
    if (CreateAclTensor(host, {windowLen}, deviceAddr, dtype, &t) != 0) {
        return nullptr;
    }
    return t;
}

aclTensor* MakeOutputTensor(int64_t batch, int64_t signalLen, uint64_t dimNum, aclDataType dtype, void** deviceAddr)
{
    aclTensor* t = nullptr;
    if (dimNum == 2) {
        if (dtype == aclDataType::ACL_COMPLEX64) {
            std::vector<std::complex<float>> host(static_cast<size_t>(batch * signalLen), {0.0f, 0.0f});
            if (CreateAclTensor(host, {batch, signalLen}, deviceAddr, dtype, &t) != 0) {
                return nullptr;
            }
            return t;
        }
        std::vector<float> host(static_cast<size_t>(batch * signalLen), 0.0f);
        if (CreateAclTensor(host, {batch, signalLen}, deviceAddr, dtype, &t) != 0) {
            return nullptr;
        }
        return t;
    }
    std::vector<std::complex<float>> host(static_cast<size_t>(batch * signalLen), {0.0f, 0.0f});
    if (CreateAclTensor(host, {batch, signalLen, 1}, deviceAddr, dtype, &t) != 0) {
        return nullptr;
    }
    return t;
}

aclTensor* MakeDescriptorInputTensor(int64_t channel, int64_t nFft, int64_t frames, void** deviceAddr)
{
    auto ret = aclrtMalloc(deviceAddr, 64, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ::ACL_SUCCESS) {
        return nullptr;
    }
    std::vector<int64_t> dims = {channel, nFft, frames};
    std::vector<int64_t> strides = {1, 1, 1};
    aclTensor* t = aclCreateTensor(dims.data(), dims.size(), aclDataType::ACL_COMPLEX64, strides.data(), 0,
                                   aclFormat::ACL_FORMAT_ND, dims.data(), dims.size(), *deviceAddr);
    if (t == nullptr) {
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
    }
    return t;
}

} // namespace

TEST(TestFftIstftHost, PlanRejectFloatInput)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_FLOAT, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanReject2DimInput)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    std::vector<std::complex<float>> host(128 * 6, {1.0f, 0.5f});
    aclTensor* input = nullptr;
    ASSERT_EQ(CreateAclTensor(host, {128, 6}, &inputAddr, aclDataType::ACL_COMPLEX64, &input), 0);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanRejectNfftUpperBound)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 1500, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 1500, 32, 1500, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanRejectWinLengthMismatch)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 64, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanRejectHopBeyondWin)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 129, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanRejectZeroHop)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 0, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanRejectSingleFrame)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 1, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanRejectFftSizeDimMismatch)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 64, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanAcceptNfft1499Boundary)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 1499, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 1499, 32, 1499, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_SUCCESS);
    size_t workSize = 0;
    EXPECT_EQ(asdFftGetWorkspaceSize(handle, workSize), AsdSip::ErrorType::ACL_SUCCESS);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanWorkspaceDerivable)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(2, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_SUCCESS);
    size_t workSize = 0;
    ASSERT_EQ(asdFftGetWorkspaceSize(handle, workSize), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_GT(workSize, size_t(0));
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, C2CRejectsIstftPlanBeforeWorkspaceCheck)
{
    MkiRtStream stream = OpTestInit(0);
    void* spectrumAddr = nullptr;
    void* inputAddr = nullptr;
    void* outputAddr = nullptr;
    aclTensor* spectrum = MakeInputTensor(2, 128, 6, aclDataType::ACL_COMPLEX64, &spectrumAddr);
    // Match the internal inverse FFT (batch = channels * frames) on both sides.
    aclTensor* input = MakeOutputTensor(12, 128, 2, aclDataType::ACL_COMPLEX64, &inputAddr);
    aclTensor* output = MakeOutputTensor(12, 128, 2, aclDataType::ACL_COMPLEX64, &outputAddr);
    ASSERT_NE(spectrum, nullptr);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdFftIstftMakePlan(handle, spectrum, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftExecC2C(handle, input, output), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(spectrum, spectrumAddr);
    DestroyAclTensorWithAddr(input, inputAddr);
    DestroyAclTensorWithAddr(output, outputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, ExecRejectWindowDtype)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    void* windowAddr = nullptr;
    void* outputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);
    aclTensor* window = MakeWindowTensor(128, aclDataType::ACL_INT32, &windowAddr);
    ASSERT_NE(window, nullptr);
    aclTensor* output = MakeOutputTensor(1, 160, 2, aclDataType::ACL_COMPLEX64, &outputAddr);
    ASSERT_NE(output, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftExecIstft(handle, input, window, output), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    DestroyAclTensorWithAddr(window, windowAddr);
    DestroyAclTensorWithAddr(output, outputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, ExecRejectWindowLen)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    void* windowAddr = nullptr;
    void* outputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);
    aclTensor* window = MakeWindowTensor(64, aclDataType::ACL_FLOAT, &windowAddr);
    ASSERT_NE(window, nullptr);
    aclTensor* output = MakeOutputTensor(1, 160, 2, aclDataType::ACL_COMPLEX64, &outputAddr);
    ASSERT_NE(output, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftExecIstft(handle, input, window, output), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    DestroyAclTensorWithAddr(window, windowAddr);
    DestroyAclTensorWithAddr(output, outputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, ExecRejectOutputSignalLen)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    void* windowAddr = nullptr;
    void* outputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);
    aclTensor* window = MakeWindowTensor(128, aclDataType::ACL_FLOAT, &windowAddr);
    ASSERT_NE(window, nullptr);
    // 期望长度推导：center=true 时 outSignalLen = hop*(nFrames-1) = 32*5 = 160，传入错误长度
    aclTensor* output = MakeOutputTensor(1, 161, 2, aclDataType::ACL_COMPLEX64, &outputAddr);
    ASSERT_NE(output, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftExecIstft(handle, input, window, output), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    DestroyAclTensorWithAddr(window, windowAddr);
    DestroyAclTensorWithAddr(output, outputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, ExecRejectOutputDim)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    void* windowAddr = nullptr;
    void* outputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);
    aclTensor* window = MakeWindowTensor(128, aclDataType::ACL_FLOAT, &windowAddr);
    ASSERT_NE(window, nullptr);
    aclTensor* output = MakeOutputTensor(1, 160, 3, aclDataType::ACL_COMPLEX64, &outputAddr);
    ASSERT_NE(output, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftExecIstft(handle, input, window, output), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    DestroyAclTensorWithAddr(window, windowAddr);
    DestroyAclTensorWithAddr(output, outputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, ExecRejectUnplannedHandle)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    void* windowAddr = nullptr;
    void* outputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);
    aclTensor* window = MakeWindowTensor(128, aclDataType::ACL_FLOAT, &windowAddr);
    ASSERT_NE(window, nullptr);
    aclTensor* output = MakeOutputTensor(1, 160, 2, aclDataType::ACL_COMPLEX64, &outputAddr);
    ASSERT_NE(output, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    // asdFftCreate 即在 FFTPlanCache 建立空 plan（doesPlanExist 为真）：未建 istft 步骤时
    // workspace 推导为 0 且返回成功（非 INVALID_PARAM），asdFftIstftMakePlan 后才有非零 workspace；
    // exec 侧对空 plan 的输入匹配校验仍拒绝（istftDesc 全零与入参形状不一致）
    size_t workSize = 0;
    EXPECT_EQ(asdFftGetWorkspaceSize(handle, workSize), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(workSize, size_t(0));
    EXPECT_EQ(asdFftExecIstft(handle, input, window, output), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    DestroyAclTensorWithAddr(window, windowAddr);
    DestroyAclTensorWithAddr(output, outputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

// 非 istft 的裸 1D C2R plan 句柄调 asdFftExecIstft 必须拒绝（issue #608）：istft plan 的
// fftType 恒为 C2C（returnComplex=false 在 makePlan 参数检查阶段强制改写为 true），
// 原 MatchIstftC2R else 分支删除后由显式 fftType 守卫保持拦截口径，错误码不变
TEST(TestFftIstftHost, ExecRejectNonIstftC2RPlanHandle)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    void* windowAddr = nullptr;
    void* outputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);
    aclTensor* window = MakeWindowTensor(128, aclDataType::ACL_FLOAT, &windowAddr);
    ASSERT_NE(window, nullptr);
    aclTensor* output = MakeOutputTensor(1, 160, 2, aclDataType::ACL_COMPLEX64, &outputAddr);
    ASSERT_NE(output, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdFftMakePlan1D(handle, 128, asdFftType::ASCEND_FFT_C2R, asdFftDirection::ASCEND_FFT_FORWARD, 6),
              AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftExecIstft(handle, input, window, output), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    DestroyAclTensorWithAddr(window, windowAddr);
    DestroyAclTensorWithAddr(output, outputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

// 已销毁句柄调 asdFftIstftMakePlan 必须返回错误码而非崩溃（issue #715）：plan 缓存查询
// 与 create/destroy 互斥后，destroyed handle 在入口存在性检查即被拒绝，不进入 getPlan；
// 并发 create/destroy 交叉场景的容器数据竞争与 out_of_range 穿透由锁内复核消灭（无法在
// 单线程 UT 中确定性复现竞争窗口，见 PR 说明）
TEST(TestFftIstftHost, PlanRejectDestroyedHandle)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeInputTensor(1, 128, 6, aclDataType::ACL_COMPLEX64, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    asdFftDestroy(handle);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanRejectZeroChannel)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeDescriptorInputTensor(0, 128, 6, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanRejectBatchMulOverflow)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    aclTensor* input = MakeDescriptorInputTensor(1LL << 40, 128, 1LL << 25, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestFftIstftHost, PlanRejectSignalLenOverflow)
{
    MkiRtStream stream = OpTestInit(0);
    void* inputAddr = nullptr;
    const int64_t overflowFrames = (std::numeric_limits<int64_t>::max() / 32) + 2;
    aclTensor* input = MakeDescriptorInputTensor(1, 128, overflowFrames, &inputAddr);
    ASSERT_NE(input, nullptr);

    asdFftHandle handle;
    ASSERT_EQ(asdFftCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdFftIstftMakePlan(handle, input, 128, 32, 128, true, false, false, 0, true),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    asdFftDestroy(handle);
    DestroyAclTensorWithAddr(input, inputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}
