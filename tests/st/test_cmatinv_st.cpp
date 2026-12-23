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

TEST(TestBlasCmatinvBatchedPositive, InverseResidual)
{
    BlasCase test;
    constexpr int64_t N = 8;
    constexpr int64_t BATCH = 2;
    std::vector<std::complex<float>> matrix(BATCH * N * N);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t row = 0; row < N; ++row) {
            for (int64_t col = 0; col < N; ++col) {
                const float real = (row == col) ? 4.0f : 0.03125f * static_cast<float>((row + col + batch) % 3 + 1);
                matrix[(batch * N + row) * N + col] = {real, (row == col) ? 0.0f : 0.015625f * (row - col)};
            }
        }
    }
    std::vector<std::complex<float>> inverse(matrix.size());
    std::vector<int32_t> info(BATCH, -1);
    SipSt::Tensor a;
    SipSt::Tensor ainv;
    SipSt::Tensor infoTensor;
    ASSERT_EQ(a.Create(matrix, {BATCH, N, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(ainv.Create(inverse, {BATCH, N, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(infoTensor.Create(info, {BATCH}, ACL_INT32), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCmatinvBatchedPlan(test.handle, N, BATCH), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCmatinvBatched(test.handle, N, a.value, N, ainv.value, N, infoTensor.value, BATCH),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    ainv.Read(inverse);
    // The current API reserves but ignores info. Verify the inverse itself instead.
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t row = 0; row < N; ++row) {
            for (int64_t col = 0; col < N; ++col) {
                std::complex<double> value{};
                for (int64_t k = 0; k < N; ++k) {
                    value += std::complex<double>(matrix[(batch * N + row) * N + k]) *
                             std::complex<double>(inverse[(batch * N + k) * N + col]);
                }
                const std::complex<double> expected(row == col ? 1.0 : 0.0);
                ASSERT_LE(std::abs(value - expected), 2e-4) << "batch=" << batch << " row=" << row << " col=" << col;
            }
        }
    }
}

TEST(TestBlasCmatinvBatchedPositive, InverseComplex32Residual)
{
    BlasCase test;
    constexpr int64_t N = 8;
    constexpr int64_t BATCH = 2;
    std::vector<std::complex<float>> matrix(BATCH * N * N);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t row = 0; row < N; ++row) {
            for (int64_t col = 0; col < N; ++col) {
                const float real = (row == col) ? 4.0f : 0.03125f * static_cast<float>((row + col + batch) % 3 + 1);
                matrix[(batch * N + row) * N + col] = {real, (row == col) ? 0.0f : 0.015625f * (row - col)};
            }
        }
    }
    const auto matrixHalf = SipSt::FloatToHalf(matrix);
    std::vector<std::complex<op::fp16_t>> inverse(matrix.size());
    SipSt::Tensor a;
    SipSt::Tensor ainv;
    ASSERT_EQ(a.Create(matrixHalf, {BATCH, N, N}, ACL_COMPLEX32), 0);
    ASSERT_EQ(ainv.Create(inverse, {BATCH, N, N}, ACL_COMPLEX32), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeHCmatinvBatchedPlan(test.handle, N, BATCH), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasHCmatinvBatched(test.handle, N, a.value, N, ainv.value, N, nullptr, BATCH),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    ainv.Read(inverse);
    const auto inverseFloat = SipSt::HalfToFloat(inverse);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t row = 0; row < N; ++row) {
            for (int64_t col = 0; col < N; ++col) {
                std::complex<double> value{};
                for (int64_t k = 0; k < N; ++k) {
                    value += std::complex<double>(matrix[(batch * N + row) * N + k]) *
                             std::complex<double>(inverseFloat[(batch * N + k) * N + col]);
                }
                const std::complex<double> expected(row == col ? 1.0 : 0.0);
                ASSERT_LE(std::abs(value - expected), 2e-3) << "batch=" << batch << " row=" << row << " col=" << col;
            }
        }
    }
}

TEST(TestBlasSmatinvBatchedPositive, InverseFloat16Residual)
{
    BlasCase test;
    constexpr int64_t N = 8;
    constexpr int64_t BATCH = 2;
    std::vector<float> matrix(BATCH * N * N);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t row = 0; row < N; ++row) {
            for (int64_t col = 0; col < N; ++col) {
                matrix[(batch * N + row) * N + col] = (row == col) ?
                                                          4.0f :
                                                          0.03125f * static_cast<float>((row + col + batch) % 3 + 1);
            }
        }
    }
    std::vector<op::fp16_t> matrixHalf;
    matrixHalf.reserve(matrix.size());
    for (float value : matrix) {
        matrixHalf.emplace_back(value);
    }
    std::vector<op::fp16_t> inverse(matrix.size());
    SipSt::Tensor a;
    SipSt::Tensor ainv;
    ASSERT_EQ(a.Create(matrixHalf, {BATCH, N, N}, ACL_FLOAT16), 0);
    ASSERT_EQ(ainv.Create(inverse, {BATCH, N, N}, ACL_FLOAT16), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeSmatinvBatchedPlan(test.handle, N, BATCH), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasHSmatinvBatched(test.handle, N, a.value, N, ainv.value, N, nullptr, BATCH),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    ainv.Read(inverse);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t row = 0; row < N; ++row) {
            for (int64_t col = 0; col < N; ++col) {
                double value = 0.0;
                for (int64_t k = 0; k < N; ++k) {
                    value += static_cast<double>(matrix[(batch * N + row) * N + k]) *
                             static_cast<double>(static_cast<float>(inverse[(batch * N + k) * N + col]));
                }
                const double expected = row == col ? 1.0 : 0.0;
                ASSERT_LE(std::abs(value - expected), 2e-3) << "batch=" << batch << " row=" << row << " col=" << col;
            }
        }
    }
}
