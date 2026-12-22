/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include "tests/common/st_device_test.h"

using SipSt::BlasCase;
using SipSt::ComplexValues;
using SipSt::ExpectNear;

TEST(TestBlasAsumPositive, SasumGolden)
{
    BlasCase test;
    std::vector<float> input{3.0f, -4.0f, 1.5f, -2.5f};
    std::vector<float> output(1);
    SipSt::Tensor x;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(input, {4}, ACL_FLOAT), 0);
    ASSERT_EQ(result.Create(output, {1}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeAsumPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSasum(test.handle, 4, x.value, 1, result.value), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(output);
    ExpectNear(output, std::vector<float>{11.0f});
}

TEST(TestBlasAsumPositive, ScasumGolden)
{
    BlasCase test;
    auto input = ComplexValues(6);
    std::vector<float> output(1);
    SipSt::Tensor x;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(input, {6}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(output, {1}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeAsumPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasScasum(test.handle, 6, x.value, 1, result.value), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(output);
    float expected = 0;
    for (auto value : input) {
        expected += std::abs(value.real()) + std::abs(value.imag());
    }
    ExpectNear(output, std::vector<float>{expected});
}

TEST(TestBlasCalPositive, SscalGolden)
{
    BlasCase test;
    std::vector<float> values{-1.0f, 2.0f, 0.5f, 4.0f};
    SipSt::Tensor x;
    ASSERT_EQ(x.Create(values, {4}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCalPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSscal(test.handle, 4, -2.0f, x.value, 1), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(values);
    ExpectNear(values, std::vector<float>{2.0f, -4.0f, -1.0f, -8.0f});
}

TEST(TestBlasCalPositive, CsscalGolden)
{
    BlasCase test;
    auto values = ComplexValues(5);
    auto expected = values;
    SipSt::Tensor x;
    ASSERT_EQ(x.Create(values, {5}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCalPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCsscal(test.handle, 5, 1.5f, x.value, 1), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(values);
    for (auto& value : expected) {
        value *= 1.5f;
    }
    ExpectNear(values, expected);
}

TEST(TestBlasCaxpyPositive, CaxpyGolden)
{
    BlasCase test;
    auto xValues = ComplexValues(6);
    auto yValues = ComplexValues(6, 1);
    auto expected = yValues;
    const std::complex<float> alpha{0.5f, -0.25f};
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(xValues, {6}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {6}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCaxpyPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCaxpy(test.handle, 6, alpha, x.value, 1, y.value, 1), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    y.Read(yValues);
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] += alpha * xValues[i];
    }
    ExpectNear(yValues, expected);
}

TEST(TestBlasCgemmPositive, CgemmGolden)
{
    BlasCase test;
    constexpr int64_t M = 2;
    constexpr int64_t N = 2;
    constexpr int64_t K = 3;
    auto aValues = ComplexValues(M * K);
    auto bValues = ComplexValues(K * N, 1);
    auto cValues = ComplexValues(M * N, 2);
    const auto initialC = cValues;
    SipSt::Tensor a;
    SipSt::Tensor b;
    SipSt::Tensor c;
    ASSERT_EQ(a.Create(aValues, {M, K}, ACL_COMPLEX64), 0);
    ASSERT_EQ(b.Create(bValues, {K, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(c.Create(cValues, {M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCgemmPlan(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N,
                                           AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M, N, K, M, K, M),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    const std::complex<float> alpha{1.0f, 0.25f}, beta{-0.5f, 0.0f};
    ASSERT_EQ(AsdSip::asdBlasCgemm(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N,
                                   AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M, N, K, alpha, a.value, M, b.value, K,
                                   beta, c.value, M),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    c.Read(cValues);
    std::vector<std::complex<double>> expected(M * N);
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            std::complex<double> sum{};
            for (int64_t k = 0; k < K; ++k) {
                sum += std::complex<double>(aValues[i + k * M]) * std::complex<double>(bValues[k + j * K]);
            }
            expected[i + j * M] = std::complex<double>(alpha) * sum +
                                  std::complex<double>(beta) * std::complex<double>(initialC[i + j * M]);
        }
    }
    ExpectNear(cValues, expected);
}

TEST(TestBlasCgemmBatchedPositive, CgemmBatchedGolden)
{
    BlasCase test;
    constexpr int64_t BATCH = 2;
    constexpr int64_t M = 2;
    constexpr int64_t N = 2;
    constexpr int64_t K = 2;
    auto aValues = ComplexValues(BATCH * M * K);
    auto bValues = ComplexValues(BATCH * K * N, 1);
    std::vector<std::complex<float>> cValues(BATCH * M * N);
    SipSt::Tensor a;
    SipSt::Tensor b;
    SipSt::Tensor c;
    ASSERT_EQ(a.Create(aValues, {BATCH, M, K}, ACL_COMPLEX64), 0);
    ASSERT_EQ(b.Create(bValues, {BATCH, K, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(c.Create(cValues, {BATCH, M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCgemmBatchedPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    const std::complex<float> alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
    ASSERT_EQ(AsdSip::asdBlasCgemmBatched(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N,
                                          AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M, N, K, alpha, a.value, K, b.value,
                                          N, beta, c.value, N, BATCH),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    c.Read(cValues);
    std::vector<std::complex<double>> expected(BATCH * M * N);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                for (int64_t k = 0; k < K; ++k) {
                    expected[(batch * M + i) * N + j] += std::complex<double>(aValues[(batch * M + i) * K + k]) *
                                                         std::complex<double>(bValues[(batch * K + k) * N + j]);
                }
            }
        }
    }
    ExpectNear(cValues, expected);
}

TEST(TestBlasCgercPositive, CgercGolden)
{
    BlasCase test;
    auto xValues = ComplexValues(3);
    auto yValues = ComplexValues(2, 1);
    auto aValues = ComplexValues(6, 2);
    auto expected = aValues;
    const std::complex<float> alpha{0.5f, 0.25f};
    SipSt::Tensor x;
    SipSt::Tensor y;
    SipSt::Tensor a;
    ASSERT_EQ(x.Create(xValues, {3}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {2}, ACL_COMPLEX64), 0);
    ASSERT_EQ(a.Create(aValues, {3, 2}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCgercPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCgerc(test.handle, 3, 2, alpha, x.value, 1, y.value, 1, a.value, 3),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    a.Read(aValues);
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            expected[i * 2 + j] += alpha * xValues[i] * std::conj(yValues[j]);
        }
    }
    ExpectNear(aValues, expected);
}

TEST(TestBlasColwiseMulPositive, ColwiseMulGolden)
{
    BlasCase test;
    auto matValues = ComplexValues(6);
    auto vecValues = ComplexValues(2, 1);
    std::vector<std::complex<float>> resultValues(6);
    SipSt::Tensor mat;
    SipSt::Tensor vec;
    SipSt::Tensor result;
    ASSERT_EQ(mat.Create(matValues, {2, 3}, ACL_COMPLEX64), 0);
    ASSERT_EQ(vec.Create(vecValues, {2}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(resultValues, {2, 3}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeColwiseMulPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasColwiseMul(test.handle, 2, 3, mat.value, vec.value, result.value),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    std::vector<std::complex<double>> expected(resultValues.size());
    for (size_t i = 0; i < resultValues.size(); ++i) {
        expected[i] = std::complex<double>(matValues[i]) * std::complex<double>(vecValues[i / 3]);
    }
    ExpectNear(resultValues, expected);
}

TEST(TestBlasComplexMatDotPositive, ComplexMatDotGolden)
{
    BlasCase test;
    auto xValues = ComplexValues(6);
    auto yValues = ComplexValues(6, 1);
    std::vector<std::complex<float>> resultValues(6);
    SipSt::Tensor x;
    SipSt::Tensor y;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(xValues, {2, 3}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {2, 3}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(resultValues, {2, 3}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeComplexMatDotPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasComplexMatDot(test.handle, 2, 3, x.value, y.value, result.value),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    std::vector<std::complex<double>> expected(resultValues.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = std::complex<double>(xValues[i]) * std::complex<double>(yValues[i]);
    }
    ExpectNear(resultValues, expected);
}

TEST(TestBlasCsrotPositive, CsrotGolden)
{
    BlasCase test;
    auto xValues = ComplexValues(5);
    auto yValues = ComplexValues(5, 1);
    auto expectedX = xValues;
    auto expectedY = yValues;
    constexpr float C = 0.6f;
    constexpr float S = 0.8f;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(xValues, {5}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {5}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeRotPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCsrot(test.handle, 5, x.value, 1, y.value, 1, C, S), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    y.Read(yValues);
    // The reference is evaluated from immutable inputs, not the updated x.
    auto originalX = ComplexValues(5);
    auto originalY = ComplexValues(5, 1);
    for (size_t i = 0; i < xValues.size(); ++i) {
        expectedX[i] = C * originalX[i] + S * originalY[i];
        expectedY[i] = C * originalY[i] - S * originalX[i];
    }
    ExpectNear(xValues, expectedX);
    ExpectNear(yValues, expectedY);
}

TEST(TestBlasSwapPositive, SswapGolden)
{
    BlasCase test;
    std::vector<float> xValues{1, 2, 3, 4};
    std::vector<float> yValues{-1, -2, -3, -4};
    auto expectedX = yValues;
    auto expectedY = xValues;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(xValues, {4}, ACL_FLOAT), 0);
    ASSERT_EQ(y.Create(yValues, {4}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeSwapPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSswap(test.handle, 4, x.value, 1, y.value, 1), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    y.Read(yValues);
    ExpectNear(xValues, expectedX);
    ExpectNear(yValues, expectedY);
}

TEST(TestBlasSwapPositive, CswapGolden)
{
    BlasCase test;
    auto xValues = ComplexValues(5);
    auto yValues = ComplexValues(5, 1);
    auto expectedX = yValues;
    auto expectedY = xValues;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(xValues, {5}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {5}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeSwapPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCswap(test.handle, 5, x.value, 1, y.value, 1), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    y.Read(yValues);
    ExpectNear(xValues, expectedX);
    ExpectNear(yValues, expectedY);
}

TEST(TestBlasStrmvPositive, TriangularGolden)
{
    BlasCase test;
    constexpr int64_t N = 4;
    std::vector<float> matrix(N * N, 0);
    std::vector<float> xValues(N);
    for (int64_t i = 0; i < N; ++i) {
        xValues[i] = static_cast<float>(i + 1);
        for (int64_t j = i; j < N; ++j) {
            matrix[i + j * N] = (i == j) ? 2.0f : 0.25f * static_cast<float>(j + 1);
        }
    }
    auto expected = xValues;
    SipSt::Tensor a;
    SipSt::Tensor x;
    ASSERT_EQ(a.Create(matrix, {N, N}, ACL_FLOAT), 0);
    ASSERT_EQ(x.Create(xValues, {N}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeStrmvPlan(test.handle, AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                                           AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, N),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasStrmv(test.handle, AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                                   AsdSip::asdBlasOperation_t::ASDBLAS_OP_N,
                                   AsdSip::asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, N, a.value, N, x.value, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    for (int64_t i = 0; i < N; ++i) {
        float sum = 0;
        for (int64_t j = i; j < N; ++j) {
            sum += matrix[i + j * N] * expected[j];
        }
        expected[i] = sum;
    }
    ExpectNear(xValues, expected);
}

TEST(TestBlasCtrmvPositive, TriangularGolden)
{
    BlasCase test;
    constexpr int64_t N = 4;
    std::vector<std::complex<float>> matrix(N * N);
    auto xValues = ComplexValues(N);
    for (int64_t i = 0; i < N; ++i) {
        for (int64_t j = i; j < N; ++j) {
            matrix[i + j * N] = (i == j) ? std::complex<float>{2, 0} : std::complex<float>{0.25f, -0.125f};
        }
    }
    auto expected = xValues;
    SipSt::Tensor a;
    SipSt::Tensor x;
    ASSERT_EQ(a.Create(matrix, {N, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(x.Create(xValues, {N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCtrmvPlan(test.handle, AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER, N),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCtrmv(test.handle, AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                                   AsdSip::asdBlasOperation_t::ASDBLAS_OP_N,
                                   AsdSip::asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, N, a.value, N, x.value, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    for (int64_t i = 0; i < N; ++i) {
        std::complex<double> sum{};
        for (int64_t j = i; j < N; ++j) {
            sum += std::complex<double>(matrix[i + j * N]) * std::complex<double>(expected[j]);
        }
        expected[i] = sum;
    }
    ExpectNear(xValues, expected);
}
