/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// asdBlasCgemv 转置路径正向校验（issue #722）：cgemv_do_trans.cce slide>=1 的 rr 部分积
// 原 vmla dst 误写 Xbase_r，水平分片 numSlide>=2（dim>64）时 y 实部静默缺项；修复后
// dim>64 的 OP_T/OP_C 结果与 host 双精度 golden 一致，dim=64 边界与 OP_N 路径回归无变化。
// 转置用例取方阵（dim==m==n）：host 形状契约 x=n/y=m 与转置路径 x=m/y=n 的消费口径仅在
// 方阵下同时成立，非方阵转置的形状契约属独立问题不在本 issue 范围。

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

std::complex<float> TestValue(int64_t idx, int64_t salt)
{
    float re = 0.625f + static_cast<float>((idx * 7 + salt) % 13) / 16.0f;
    float im = -0.375f + static_cast<float>((idx * 5 + salt) % 9) / 12.0f;
    return {re, im};
}

// 方阵转置用例：A 为 dim*dim 列主序，golden y[v] = alpha * sum_j op(A)[j][v] * x[j]
void RunCgemvTransCase(asdBlasOperation_t trans, int64_t dim)
{
    MkiRtStream stream = OpTestInit(0);

    std::vector<std::complex<float>> aHost(dim * dim);
    for (int64_t col = 0; col < dim; col++) {
        for (int64_t row = 0; row < dim; row++) {
            aHost[col * dim + row] = TestValue(row * dim + col, trans == asdBlasOperation_t::ASDBLAS_OP_T ? 1 : 2);
        }
    }
    std::vector<std::complex<float>> xHost(dim);
    for (int64_t i = 0; i < dim; i++) {
        xHost[i] = TestValue(i, 3);
    }
    std::vector<std::complex<float>> yHost(dim, {0.0f, 0.0f});

    aclTensor* aclA = nullptr;
    aclTensor* aclX = nullptr;
    aclTensor* aclY = nullptr;
    void* aAddr = nullptr;
    void* xAddr = nullptr;
    void* yAddr = nullptr;
    ASSERT_EQ(CreateAclTensor(aHost, std::vector<int64_t>{dim, dim}, &aAddr, aclDataType::ACL_COMPLEX64, &aclA), 0);
    ASSERT_EQ(CreateAclTensor(xHost, std::vector<int64_t>{dim}, &xAddr, aclDataType::ACL_COMPLEX64, &aclX), 0);
    ASSERT_EQ(CreateAclTensor(yHost, std::vector<int64_t>{dim}, &yAddr, aclDataType::ACL_COMPLEX64, &aclY), 0);

    asdBlasHandle handle;
    ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeCgemvPlan(handle, trans, dim, dim, aclY, 1), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasSetStream(handle, static_cast<aclrtStream>(stream)), AsdSip::ErrorType::ACL_SUCCESS);

    std::complex<float> alpha(1.5f, -0.5f);
    std::complex<float> beta(0.0f, 0.0f);
    ASSERT_EQ(asdBlasCgemv(handle, trans, dim, dim, alpha, aclA, dim, aclX, 1, beta, aclY, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasSynchronize(handle), AsdSip::ErrorType::ACL_SUCCESS);
    asdBlasDestroy(handle);

    std::vector<std::complex<float>> yOut(dim, {0.0f, 0.0f});
    ASSERT_EQ(aclrtMemcpy(yOut.data(), dim * sizeof(std::complex<float>), yAddr, dim * sizeof(std::complex<float>),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ::ACL_SUCCESS);

    for (int64_t i = 0; i < dim; i++) {
        std::complex<double> sum(0.0, 0.0);
        for (int64_t j = 0; j < dim; j++) {
            std::complex<double> av(aHost[i * dim + j].real(), aHost[i * dim + j].imag());
            std::complex<double> xv(xHost[j].real(), xHost[j].imag());
            sum += (trans == asdBlasOperation_t::ASDBLAS_OP_C) ? std::conj(av) * xv : av * xv;
        }
        std::complex<double> golden = std::complex<double>(alpha.real(), alpha.imag()) * sum;
        std::complex<double> actual(yOut[i].real(), yOut[i].imag());
        double rel = std::abs(actual - golden) / (std::abs(golden) + 1e-10);
        EXPECT_LT(rel, kRelTol) << "dim=" << dim << " trans=" << static_cast<int>(trans) << " y[" << i << "]";
    }

    aclDestroyTensor(aclA);
    aclDestroyTensor(aclX);
    aclDestroyTensor(aclY);
    aclrtFree(aAddr);
    aclrtFree(xAddr);
    aclrtFree(yAddr);

    TensorContext context;
    OpTestEnd(0, context, stream);
}

void RunCgemvNoTransCase(int64_t m, int64_t n)
{
    MkiRtStream stream = OpTestInit(0);

    std::vector<std::complex<float>> aHost(m * n);
    for (int64_t col = 0; col < n; col++) {
        for (int64_t row = 0; row < m; row++) {
            aHost[col * m + row] = TestValue(row * n + col, 4);
        }
    }
    std::vector<std::complex<float>> xHost(n);
    for (int64_t i = 0; i < n; i++) {
        xHost[i] = TestValue(i, 5);
    }
    std::vector<std::complex<float>> yHost(m, {0.0f, 0.0f});

    aclTensor* aclA = nullptr;
    aclTensor* aclX = nullptr;
    aclTensor* aclY = nullptr;
    void* aAddr = nullptr;
    void* xAddr = nullptr;
    void* yAddr = nullptr;
    ASSERT_EQ(CreateAclTensor(aHost, std::vector<int64_t>{m, n}, &aAddr, aclDataType::ACL_COMPLEX64, &aclA), 0);
    ASSERT_EQ(CreateAclTensor(xHost, std::vector<int64_t>{n}, &xAddr, aclDataType::ACL_COMPLEX64, &aclX), 0);
    ASSERT_EQ(CreateAclTensor(yHost, std::vector<int64_t>{m}, &yAddr, aclDataType::ACL_COMPLEX64, &aclY), 0);

    asdBlasHandle handle;
    ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeCgemvPlan(handle, asdBlasOperation_t::ASDBLAS_OP_N, m, n, aclY, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasSetStream(handle, static_cast<aclrtStream>(stream)), AsdSip::ErrorType::ACL_SUCCESS);

    std::complex<float> alpha(1.25f, 0.75f);
    std::complex<float> beta(0.0f, 0.0f);
    ASSERT_EQ(asdBlasCgemv(handle, asdBlasOperation_t::ASDBLAS_OP_N, m, n, alpha, aclA, m, aclX, 1, beta, aclY, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasSynchronize(handle), AsdSip::ErrorType::ACL_SUCCESS);
    asdBlasDestroy(handle);

    std::vector<std::complex<float>> yOut(m, {0.0f, 0.0f});
    ASSERT_EQ(aclrtMemcpy(yOut.data(), m * sizeof(std::complex<float>), yAddr, m * sizeof(std::complex<float>),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ::ACL_SUCCESS);

    for (int64_t i = 0; i < m; i++) {
        std::complex<double> sum(0.0, 0.0);
        for (int64_t j = 0; j < n; j++) {
            std::complex<double> av(aHost[j * m + i].real(), aHost[j * m + i].imag());
            std::complex<double> xv(xHost[j].real(), xHost[j].imag());
            sum += av * xv;
        }
        std::complex<double> golden = std::complex<double>(alpha.real(), alpha.imag()) * sum;
        std::complex<double> actual(yOut[i].real(), yOut[i].imag());
        double rel = std::abs(actual - golden) / (std::abs(golden) + 1e-10);
        EXPECT_LT(rel, kRelTol) << "m=" << m << " OP_N y[" << i << "]";
    }

    aclDestroyTensor(aclA);
    aclDestroyTensor(aclX);
    aclDestroyTensor(aclY);
    aclrtFree(aAddr);
    aclrtFree(xAddr);
    aclrtFree(yAddr);

    TensorContext context;
    OpTestEnd(0, context, stream);
}

} // namespace

// issue #722：dim>64 时转置路径 slide>=1 的 rr 部分积必须参与归约
TEST(TestBlasCgemvTrans, OpTMGreaterThan64Golden) { RunCgemvTransCase(asdBlasOperation_t::ASDBLAS_OP_T, 68); }

TEST(TestBlasCgemvTrans, OpCGreaterThan64Golden) { RunCgemvTransCase(asdBlasOperation_t::ASDBLAS_OP_C, 68); }

// dim=64 边界（单 slide）回归：修复前已正确，修复后不得变化
TEST(TestBlasCgemvTrans, OpTBoundary64Golden) { RunCgemvTransCase(asdBlasOperation_t::ASDBLAS_OP_T, 64); }

TEST(TestBlasCgemvTrans, OpCBoundary64Golden) { RunCgemvTransCase(asdBlasOperation_t::ASDBLAS_OP_C, 64); }

// OP_N 路径回归：不受本次修复影响
TEST(TestBlasCgemvTrans, OpNGreaterThan64Golden) { RunCgemvNoTransCase(68, 5); }
