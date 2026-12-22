/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "tests/common/st_device_test.h"

using SipSt::BlasCase;
using SipSt::ComplexValues;
using SipSt::ExpectNear;
using SipSt::FloatToHalf;
using SipSt::HalfToFloat;

TEST(TestBlasHcgemvBatchedPositive, HcgemvBatchedGolden)
{
    BlasCase test;
    constexpr int64_t BATCH = 2;
    constexpr int64_t M = 3;
    constexpr int64_t N = 2;
    auto aFloat = ComplexValues(BATCH * M * N);
    auto xFloat = ComplexValues(BATCH * N, 1);
    auto aValues = FloatToHalf(aFloat);
    auto xValues = FloatToHalf(xFloat);
    std::vector<std::complex<op::fp16_t>> yValues(BATCH * M);
    SipSt::Tensor a;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(a.Create(aValues, {BATCH, M, N}, ACL_COMPLEX32), 0);
    ASSERT_EQ(x.Create(xValues, {BATCH, N, 1}, ACL_COMPLEX32), 0);
    ASSERT_EQ(y.Create(yValues, {BATCH, M, 1}, ACL_COMPLEX32), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeHCgemvBatchedPlan(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    const std::complex<op::fp16_t> alpha{op::fp16_t(1.0f), op::fp16_t(0.0f)};
    const std::complex<op::fp16_t> beta{op::fp16_t(0.0f), op::fp16_t(0.0f)};
    ASSERT_EQ(AsdSip::asdBlasHCgemvBatched(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M, N, alpha, a.value,
                                           M, x.value, 1, beta, y.value, 1, BATCH),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    y.Read(yValues);
    std::vector<std::complex<double>> expected(BATCH * M);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                expected[batch * M + i] += std::complex<double>(aFloat[(batch * M + i) * N + j]) *
                                           std::complex<double>(xFloat[batch * N + j]);
            }
        }
    }
    ExpectNear(HalfToFloat(yValues), expected, 2e-3);
}

TEST(TestBlasHcgemmBatchedPositive, HcgemmBatchedGolden)
{
    BlasCase test;
    constexpr int64_t BATCH = 2;
    constexpr int64_t M = 2;
    constexpr int64_t N = 2;
    constexpr int64_t K = 2;
    auto aFloat = ComplexValues(BATCH * M * K);
    auto bFloat = ComplexValues(BATCH * K * N, 1);
    auto aValues = FloatToHalf(aFloat);
    auto bValues = FloatToHalf(bFloat);
    std::vector<std::complex<op::fp16_t>> cValues(BATCH * M * N);
    SipSt::Tensor a;
    SipSt::Tensor b;
    SipSt::Tensor c;
    ASSERT_EQ(a.Create(aValues, {BATCH, M, K}, ACL_COMPLEX32), 0);
    ASSERT_EQ(b.Create(bValues, {BATCH, K, N}, ACL_COMPLEX32), 0);
    ASSERT_EQ(c.Create(cValues, {BATCH, M, N}, ACL_COMPLEX32), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeHCgemmBatchedPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    const std::complex<op::fp16_t> alpha{op::fp16_t(1.0f), op::fp16_t(0.0f)};
    const std::complex<op::fp16_t> beta{op::fp16_t(0.0f), op::fp16_t(0.0f)};
    ASSERT_EQ(AsdSip::asdBlasHCgemmBatched(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N,
                                           AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M, N, K, alpha, a.value, K,
                                           b.value, N, beta, c.value, N, BATCH),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    c.Read(cValues);
    std::vector<std::complex<double>> expected(BATCH * M * N);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                for (int64_t k = 0; k < K; ++k) {
                    expected[(batch * M + i) * N + j] += std::complex<double>(aFloat[(batch * M + i) * K + k]) *
                                                         std::complex<double>(bFloat[(batch * K + k) * N + j]);
                }
            }
        }
    }
    ExpectNear(HalfToFloat(cValues), expected, 2e-3);
}
