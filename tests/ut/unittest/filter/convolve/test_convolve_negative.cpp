/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// asdConvolve 边界校验负向用例：
// - kernel 维度契约（issue #387）：文档约定滤波系数 shape 为 [k]（一维），原实现 1/2 维均
//   放行且无条件取 storageDims[0]，2 维 kernel 被静默按第 0 维处理，结果整体错误且无报错；
//   修复后非一维 kernel 应返回 ACL_ERROR_OP_INPUT_NOT_MATCH。
// - output 空指针（issue #572）：原实现 signal/kernel 校验后对三张量裸解引用 GetDataType，
//   output 全程无 ACL 校验，误传空指针宿主侧直接崩溃；修复后经 aclGetDataType 校验，
//   空指针返回 ACL_ERROR_INTERNAL_ERROR 而非崩溃。
// - signalLen>0 口径对齐（issue #746）：执行入口原仅校验 batch 维与维度数，[batch, 0]
//   形状 signal 直达内核空跑返回成功，与 asdConvolveGetWorkspaceSize 的 signalLen>0
//   校验口径不一致；修复后执行入口显式拒绝 [batch, 0] 输入。signal 校验先于
//   kernel/output 使用，两者传 nullptr 以聚焦被测分支。
// - kernelLen UB 容量上界（issue #760）：AIV 路径以固定 192KB UB 缓冲构造 kernel 矩阵，
//   元素数 (128+2k-2)*(128+4k-4) 随 kernelLen 二次增长而元素宽度上界 4B，原对 kernelLen
//   无上界校验，k>=34 时 Duplicate/SetValue 越界写 UB；修复后 k=33（恰好 192KB）放行、
//   k=34 起显式拒绝。complex64 的 kernel 矩阵按 DTYPE=float（4B/元素）写入 UB（非 8B），
//   k=10/k=11 均未超容量按公式放行。
// - 2*signalLen/batchCount 承载上限（issue #762）：AIC 路径将 2*signalLen 以 uint32 形参
//   传入 matmul 辅助函数（k_loop 按 int32 计算），batchCount 以 uint32 形参传入且
//   rowBlockIterNum 按 uint32 承载，原对 signalLen/batchCount 均无上界校验，超大 shape
//   时形参回绕或分块轮数回绕、整轮 matmul 被跳过且返回成功；修复后 signalLen > INT32_MAX/2
//   与 batchCount > UINT32_MAX 显式拒绝。超限 shape 用描述符张量（仅声明 shape 不分配
//   真实内存）构造，host 校验在进入设备执行前返回。

#include <gtest/gtest.h>
#include <complex>
#include <cstdint>
#include <vector>
#include "test_common.h"
#include "mki/utils/status/status.h"
#include "mki/utils/log/log.h"
#include "test_util/float_util.h"
#include "test_util/util.cpp"
#include "filter_api.h"
#include "acl/acl.h"
#include "aclnn/acl_meta.h"

using namespace AsdSip;

namespace {

constexpr int64_t SIGNAL_LEN = 16;

void DestroyAclTensorWithAddr(aclTensor* tensor, void* addr)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
    }
    if (addr != nullptr) {
        aclrtFree(addr);
    }
}

} // namespace

// 2 维 kernel（如 {batchCount, k}）应被显式拒绝，不再静默取 dims[0]
TEST(TestConvolveKernelDimGuard, RejectTwoDimKernel)
{
    MkiRtStream stream = OpTestInit(0);
    aclTensor* signal = nullptr;
    aclTensor* kernel = nullptr;
    aclTensor* output = nullptr;
    void* signalAddr = nullptr;
    void* kernelAddr = nullptr;
    void* outputAddr = nullptr;
    std::vector<std::complex<float>> signalHost(SIGNAL_LEN, {1.0f, 0.0f});
    std::vector<float> kernelHost(8, 1.0f);
    std::vector<std::complex<float>> outputHost(SIGNAL_LEN, {0.0f, 0.0f});
    ASSERT_EQ(CreateAclTensor(signalHost, {1, SIGNAL_LEN}, &signalAddr, aclDataType::ACL_COMPLEX64, &signal), 0);
    ASSERT_EQ(CreateAclTensor(kernelHost, {2, 4}, &kernelAddr, aclDataType::ACL_FLOAT, &kernel), 0);
    ASSERT_EQ(CreateAclTensor(outputHost, {1, SIGNAL_LEN}, &outputAddr, aclDataType::ACL_COMPLEX64, &output), 0);

    EXPECT_EQ(
        asdConvolve(signal, kernel, output, asdConvolveMode_t::ASD_CONVOLVE_SAME, static_cast<void*>(stream), nullptr),
        AsdSip::ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);

    DestroyAclTensorWithAddr(signal, signalAddr);
    DestroyAclTensorWithAddr(kernel, kernelAddr);
    DestroyAclTensorWithAddr(output, outputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

// output 传 NULL 应返回错误码而非宿主崩溃（issue #572）：signal/kernel 均合法，
// 原 :86 output->GetDataType() 对空指针直接解引用崩溃；修复后 aclGetDataType
// 校验空指针返回错误码
TEST(TestConvolveNullOutputGuard, RejectNullOutput)
{
    MkiRtStream stream = OpTestInit(0);
    aclTensor* signal = nullptr;
    aclTensor* kernel = nullptr;
    void* signalAddr = nullptr;
    void* kernelAddr = nullptr;
    std::vector<std::complex<float>> signalHost(SIGNAL_LEN, {1.0f, 0.0f});
    std::vector<float> kernelHost(8, 1.0f);
    ASSERT_EQ(CreateAclTensor(signalHost, {1, SIGNAL_LEN}, &signalAddr, aclDataType::ACL_COMPLEX64, &signal), 0);
    ASSERT_EQ(CreateAclTensor(kernelHost, {8}, &kernelAddr, aclDataType::ACL_FLOAT, &kernel), 0);

    EXPECT_EQ(
        asdConvolve(signal, kernel, nullptr, asdConvolveMode_t::ASD_CONVOLVE_SAME, static_cast<void*>(stream), nullptr),
        AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR);

    DestroyAclTensorWithAddr(signal, signalAddr);
    DestroyAclTensorWithAddr(kernel, kernelAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

// [batch, 0] 形状 signal 应被显式拒绝（issue #746）：描述符张量仅声明 shape 不分配
// 真实内存（元数据指向 64 字节缓冲），signalLen=0 时执行入口在 kernel/output 使用前
// 即返回 ACL_ERROR_OP_INPUT_NOT_MATCH
TEST(TestConvolveSignalLenGuard, RejectZeroSignalLen)
{
    MkiRtStream stream = OpTestInit(0);
    void* tinyBuf = nullptr;
    ASSERT_EQ(aclrtMalloc(&tinyBuf, 64, ACL_MEM_MALLOC_HUGE_FIRST), ::ACL_SUCCESS);

    std::vector<int64_t> zeroLenShape = {1, 0};
    std::vector<int64_t> zeroLenStrides = {0, 1};
    aclTensor* signal = aclCreateTensor(zeroLenShape.data(), zeroLenShape.size(), aclDataType::ACL_COMPLEX64,
                                        zeroLenStrides.data(), 0, aclFormat::ACL_FORMAT_ND, zeroLenShape.data(),
                                        zeroLenShape.size(), tinyBuf);
    ASSERT_NE(signal, nullptr);

    EXPECT_EQ(asdConvolve(signal, nullptr, nullptr, asdConvolveMode_t::ASD_CONVOLVE_SAME, static_cast<void*>(stream),
                          nullptr),
              AsdSip::ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);

    aclDestroyTensor(signal);
    aclrtFree(tinyBuf);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

// kernelLen UB 容量上界（issue #760）边界用例：k=33 时 kernel 矩阵 192x256=49152 元素，
// 按 4B 元素宽度恰为 192KB UB 容量放行；k=34 时 194x260=50440 元素超限显式拒绝。
// complex64 的 kernel 矩阵按 DTYPE=float（4B/元素）写入 UB（kernel 侧 kernel_ubuf_tensor
// 为 LocalTensor<float>），k=10/k=11 均未超容量按公式放行。workspace 尺寸 API 为纯 host
// 计算，不进入设备执行
TEST(TestConvolveKernelLenGuard, GetWorkspaceSizeKernelLenBoundary)
{
    size_t size = 0;
    EXPECT_EQ(asdConvolveGetWorkspaceSize(16, 33, size), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(size, static_cast<size_t>(192 * 256 * 2 * sizeof(float)));
    EXPECT_EQ(asdConvolveGetWorkspaceSize(16, 34, size), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(asdConvolveGetWorkspaceSize(16, 10, size), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdConvolveGetWorkspaceSize(16, 11, size), AsdSip::ErrorType::ACL_SUCCESS);
}

// 2*signalLen 承载上限（issue #762）边界用例：signalLen = INT32_MAX/2 时 2*signalLen =
// INT32_MAX-1 未超 int32 正域放行；INT32_MAX/2 + 1 时 2*signalLen 超 int32 正域拒绝
TEST(TestConvolveSignalLenCarryGuard, GetWorkspaceSizeSignalLenBoundary)
{
    size_t size = 0;
    constexpr int64_t kMaxSignalLen = static_cast<int64_t>(INT32_MAX) / 2;
    EXPECT_EQ(asdConvolveGetWorkspaceSize(kMaxSignalLen, 8, size), AsdSip::ErrorType::ACL_SUCCESS);
    EXPECT_EQ(asdConvolveGetWorkspaceSize(kMaxSignalLen + 1, 8, size), AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
}

// kernelLen 超 UB 容量（issue #760）执行入口拒绝：signal [1,16] complex64、kernel [34]
// float、output [1,16] complex64，执行入口在 dtype 查询前即按 kernelLen 上界返回
// ACL_ERROR_INVALID_PARAM，不进入设备执行
TEST(TestConvolveKernelLenGuard, RejectOversizedKernelLen)
{
    MkiRtStream stream = OpTestInit(0);
    aclTensor* signal = nullptr;
    aclTensor* kernel = nullptr;
    aclTensor* output = nullptr;
    void* signalAddr = nullptr;
    void* kernelAddr = nullptr;
    void* outputAddr = nullptr;
    std::vector<std::complex<float>> signalHost(SIGNAL_LEN, {1.0f, 0.0f});
    std::vector<float> kernelHost(34, 1.0f);
    std::vector<std::complex<float>> outputHost(SIGNAL_LEN, {0.0f, 0.0f});
    ASSERT_EQ(CreateAclTensor(signalHost, {1, SIGNAL_LEN}, &signalAddr, aclDataType::ACL_COMPLEX64, &signal), 0);
    ASSERT_EQ(CreateAclTensor(kernelHost, {34}, &kernelAddr, aclDataType::ACL_FLOAT, &kernel), 0);
    ASSERT_EQ(CreateAclTensor(outputHost, {1, SIGNAL_LEN}, &outputAddr, aclDataType::ACL_COMPLEX64, &output), 0);

    EXPECT_EQ(
        asdConvolve(signal, kernel, output, asdConvolveMode_t::ASD_CONVOLVE_SAME, static_cast<void*>(stream), nullptr),
        AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    DestroyAclTensorWithAddr(signal, signalAddr);
    DestroyAclTensorWithAddr(kernel, kernelAddr);
    DestroyAclTensorWithAddr(output, outputAddr);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

// 2*signalLen/batchCount 承载上限（issue #762）执行入口拒绝：描述符张量仅声明 shape 不分配
// 真实内存（元数据指向 64 字节缓冲），signalLen > INT32_MAX/2 与 batchCount > UINT32_MAX
// 的 [batch, sigLen] 输入在 kernel/output 使用前即返回 ACL_ERROR_INVALID_PARAM
TEST(TestConvolveCarryLimitGuard, RejectOversizedSignalLenAndBatch)
{
    MkiRtStream stream = OpTestInit(0);
    void* tinyBuf = nullptr;
    ASSERT_EQ(aclrtMalloc(&tinyBuf, 64, ACL_MEM_MALLOC_HUGE_FIRST), ::ACL_SUCCESS);

    // signalLen = INT32_MAX/2 + 1：2*signalLen 超 int32 正域
    std::vector<int64_t> hugeSigLenShape = {1, static_cast<int64_t>(INT32_MAX) / 2 + 1};
    std::vector<int64_t> hugeSigLenStrides = {static_cast<int64_t>(INT32_MAX) / 2 + 1, 1};
    aclTensor* signal = aclCreateTensor(hugeSigLenShape.data(), hugeSigLenShape.size(), aclDataType::ACL_COMPLEX64,
                                        hugeSigLenStrides.data(), 0, aclFormat::ACL_FORMAT_ND, hugeSigLenShape.data(),
                                        hugeSigLenShape.size(), tinyBuf);
    ASSERT_NE(signal, nullptr);
    EXPECT_EQ(asdConvolve(signal, nullptr, nullptr, asdConvolveMode_t::ASD_CONVOLVE_SAME, static_cast<void*>(stream),
                          nullptr),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    aclDestroyTensor(signal);

    // batchCount = UINT32_MAX + 1：rowBlockIterNum 等 uint32 承载回绕
    std::vector<int64_t> hugeBatchShape = {static_cast<int64_t>(UINT32_MAX) + 1, 1};
    std::vector<int64_t> hugeBatchStrides = {1, 1};
    signal = aclCreateTensor(hugeBatchShape.data(), hugeBatchShape.size(), aclDataType::ACL_COMPLEX64,
                             hugeBatchStrides.data(), 0, aclFormat::ACL_FORMAT_ND, hugeBatchShape.data(),
                             hugeBatchShape.size(), tinyBuf);
    ASSERT_NE(signal, nullptr);
    EXPECT_EQ(asdConvolve(signal, nullptr, nullptr, asdConvolveMode_t::ASD_CONVOLVE_SAME, static_cast<void*>(stream),
                          nullptr),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    aclDestroyTensor(signal);

    aclrtFree(tinyBuf);
    TensorContext context;
    OpTestEnd(0, context, stream);
}
