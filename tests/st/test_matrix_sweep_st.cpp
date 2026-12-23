/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 泛化冒烟第二部分: 矩阵类(BLAS-2/3)与批量求逆的 20 条参数化用例。
// 主参数 (M,N,K): 12 常规 + 5 边界 + 3 大规模。
// 约束派生表:
//   - kBatchedSweepCases: cgemm/hcgemm/cgemv_batched 家族 kernel 限 m,n,k <= 32
//   - kSquareSweepCases: cgemv OP_T 非方阵时 shape 校验(x==n,y==m)与转置语义冲突, 仅方阵
//   - kHalfInvSweepCases: hsmatinv/hcmatinv(fp16) 仅 n < 32, 且条件数受 fp16 精度约束
//   - kInvSweepCases: fp32/fp64 求逆, n <= 256

#include "tests/common/st_device_test.h"

#include <tuple>

using SipSt::BlasCase;
using SipSt::ComplexValues;
using SipSt::ExpectNear;
using SipSt::FloatToHalf;
using SipSt::HalfToFloat;

namespace {

// 三元组 (M, N, K): 12 常规 + 5 边界 + 3 大规模
constexpr std::tuple<int64_t, int64_t, int64_t> kSweepCases[] = {
    {2, 2, 2},
    {3, 4, 2},
    {4, 4, 4},
    {8, 8, 8},
    {7, 5, 3},
    {16, 8, 4},
    {9, 9, 9},
    {12, 6, 10},
    {10, 16, 5},
    {5, 33, 7},
    {6, 6, 33},
    {11, 13, 17},
    // 边界: 最小 / 非对齐奇数 / 跨 tile
    {1, 1, 1},
    {1, 130, 3},
    {130, 1, 3},
    {65, 65, 65},
    {3, 129, 5},
    // 大规模: 多 tile 矩阵乘
    {130, 130, 130},
    {65, 256, 130},
    {256, 65, 65},
};

// batched 家族专用: kernel 限 m,n,k 全 <= 32 (gemm_batched.cpp MAX_ELENUM_INLINE)
constexpr std::tuple<int64_t, int64_t, int64_t> kBatchedSweepCases[] = {
    {2, 2, 2},
    {3, 4, 2},
    {4, 4, 4},
    {8, 8, 8},
    {7, 5, 3},
    {16, 8, 4},
    {9, 9, 9},
    {12, 6, 10},
    {10, 16, 5},
    {6, 6, 20},
    {11, 13, 17},
    {20, 20, 20},
    // 边界: 最小 / 非对齐奇数 / 31(上限-1)
    {1, 1, 1},
    {1, 31, 3},
    {31, 1, 3},
    {32, 32, 32},
    {5, 29, 7},
    // 大规模(受 32 上限约束, 用 batch 维度补偿规模)
    {32, 32, 31},
    {30, 32, 32},
    {31, 31, 31},
};

// cgemv OP_T 专用: 仅方阵(非方阵时 x==n/y==m 校验与转置语义冲突)
constexpr std::tuple<int64_t, int64_t, int64_t> kSquareSweepCases[] = {
    {2, 2, 2},
    {3, 3, 3},
    {4, 4, 4},
    {5, 5, 5},
    {7, 7, 7},
    {8, 8, 8},
    {9, 9, 9},
    {12, 12, 12},
    {16, 16, 16},
    {17, 17, 17},
    {31, 31, 31},
    {33, 33, 33},
    // 边界: 最小 / 64 分块边界(UT golden 口径) / 非对齐奇数
    {1, 1, 1},
    {63, 63, 63},
    {64, 64, 64},
    {65, 65, 65},
    {127, 127, 127},
    // 大规模
    {128, 128, 128},
    {129, 129, 129},
    {130, 130, 130},
};

// 批量求逆的 (N, BATCH) 参数: fp32/fp64 入口
constexpr std::tuple<int64_t, int64_t> kInvSweepCases[] = {
    {1, 1},
    {2, 1},
    {3, 2},
    {4, 3},
    {5, 1},
    {8, 2},
    {7, 4},
    {9, 2},
    {11, 3},
    {13, 1},
    {16, 4},
    {17, 2},
    // 边界
    {1, 5},
    {2, 8},
    {33, 1},
    {5, 9},
    // 大规模(对角占优保证数值稳定, N 上限受半精度条件数约束取 40)
    {24, 2},
    {32, 3},
    {40, 1},
    {40, 4},
};

// fp16 求逆专用: kernel 限 n < 32 (smatinv_batched.cpp MATRIX_SHAPE_LIMIT)
constexpr std::tuple<int64_t, int64_t> kHalfInvSweepCases[] = {
    {1, 1},
    {2, 1},
    {3, 2},
    {4, 3},
    {5, 1},
    {7, 2},
    {6, 4},
    {8, 2},
    {9, 3},
    {11, 1},
    {12, 4},
    {13, 2},
    // 边界
    {1, 5},
    {2, 8},
    {31, 1},
    {3, 9},
    // 大规模(受 n<32 上限, 用 batch 维度补偿; 条件数受 fp16 精度约束)
    {16, 2},
    {20, 3},
    {24, 1},
    {28, 4},
};

// 生成对角占优矩阵(实部), 保证求逆数值稳定
inline std::vector<float> DiagonalDominantMatrix(int64_t n, int64_t batch, int salt)
{
    std::vector<float> matrix(batch * n * n, 0.0f);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                if (row == col) {
                    matrix[(b * n + row) * n + col] = 4.0f + salt;
                } else {
                    matrix[(b * n + row) * n + col] = 0.03125f * static_cast<float>(((row + col + b) % 3) + 1);
                }
            }
        }
    }
    return matrix;
}

inline std::vector<std::complex<float>> DiagonalDominantComplexMatrix(int64_t n, int64_t batch, int salt)
{
    std::vector<std::complex<float>> matrix(batch * n * n);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                if (row == col) {
                    matrix[(b * n + row) * n + col] = {4.0f + salt, 0.0f};
                } else {
                    matrix[(b * n + row) * n + col] = {0.03125f * static_cast<float>(((row + col + b) % 3) + 1),
                                                       0.015625f * static_cast<float>(row - col)};
                }
            }
        }
    }
    return matrix;
}

} // namespace

// ----------------------------------------------------------------------------
// cgemm: (M, N, K) 参数化
// ----------------------------------------------------------------------------
class TestBlasCgemmPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCgemmPositive, Sweep)
{
    const auto [M, N, K] = GetParam();
    BlasCase test;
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
    ExpectNear(cValues, expected, 2e-4);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCgemmPositive, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// cgemm_batched / hcgemm_batched
// ----------------------------------------------------------------------------
class TestBlasCgemmBatchedPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCgemmBatchedPositive, Sweep)
{
    const auto [M, N, K] = GetParam();
    constexpr int64_t BATCH = 2;
    BlasCase test;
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
    ExpectNear(cValues, expected, 2e-4);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCgemmBatchedPositive, testing::ValuesIn(kBatchedSweepCases));

class TestBlasHcgemmBatchedPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasHcgemmBatchedPositive, Sweep)
{
    const auto [M, N, K] = GetParam();
    constexpr int64_t BATCH = 2;
    BlasCase test;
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

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasHcgemmBatchedPositive, testing::ValuesIn(kBatchedSweepCases));

// ----------------------------------------------------------------------------
// cgemv: (trans, M, N) 参数化, M/N 复用 kSweepCases 的前两维
// ----------------------------------------------------------------------------
class TestBlasCgemvTrans : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCgemvTrans, SweepOpN)
{
    const auto [M, N, K] = GetParam();
    (void)K;
    BlasCase test;
    auto aValues = ComplexValues(M * N);
    auto xValues = ComplexValues(N);
    auto yValues = ComplexValues(M, 2);
    const auto initialY = yValues;
    SipSt::Tensor a;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(a.Create(aValues, {M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(x.Create(xValues, {N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {M}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCgemvPlan(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M, N, y.value, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    const std::complex<float> alpha{1.0f, 0.25f}, beta{-0.5f, 0.0f};
    ASSERT_EQ(AsdSip::asdBlasCgemv(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M, N, alpha, a.value, M,
                                   x.value, 1, beta, y.value, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    y.Read(yValues);
    std::vector<std::complex<double>> expected(M);
    for (int64_t i = 0; i < M; ++i) {
        std::complex<double> sum{};
        for (int64_t j = 0; j < N; ++j) {
            sum += std::complex<double>(aValues[i + j * M]) * std::complex<double>(xValues[j]);
        }
        expected[i] = std::complex<double>(alpha) * sum +
                      std::complex<double>(beta) * std::complex<double>(initialY[i]);
    }
    ExpectNear(yValues, expected, 2e-4);
}

TEST_P(TestBlasCgemvTrans, SweepOpT)
{
    const auto [M, N, K] = GetParam();
    (void)K;
    // y = alpha * A^T * x + beta * y: A 为 [M,N] 列主序(aValues[i + j*M]),
    // x 长度 n, y 长度 m (与 OP_N 同尺寸约定, shape 校验 x==n/y==m 不随 trans 变化)
    BlasCase test;
    auto aValues = ComplexValues(M * N);
    auto xValues = ComplexValues(N);
    auto yValues = ComplexValues(M, 2);
    const auto initialY = yValues;
    SipSt::Tensor a;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(a.Create(aValues, {M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(x.Create(xValues, {N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {M}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCgemvPlan(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_T, M, N, y.value, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    const std::complex<float> alpha{1.0f, 0.25f}, beta{-0.5f, 0.0f};
    ASSERT_EQ(AsdSip::asdBlasCgemv(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_T, M, N, alpha, a.value, M,
                                   x.value, 1, beta, y.value, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    y.Read(yValues);
    std::vector<std::complex<double>> expected(M);
    for (int64_t i = 0; i < M; ++i) {
        std::complex<double> sum{};
        for (int64_t j = 0; j < N; ++j) {
            // op(A)[i][j] = A[j][i] = aValues[j + i * M] (列主序转置取数)
            sum += std::complex<double>(aValues[j + i * M]) * std::complex<double>(xValues[j]);
        }
        expected[i] = std::complex<double>(alpha) * sum +
                      std::complex<double>(beta) * std::complex<double>(initialY[i]);
    }
    ExpectNear(yValues, expected, 2e-4);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCgemvTrans, testing::ValuesIn(kSquareSweepCases));

// ----------------------------------------------------------------------------
// cgemv_batched
// ----------------------------------------------------------------------------
class TestBlasCgemvBatchedTrans : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCgemvBatchedTrans, SweepNonTrans)
{
    const auto [M, N, K] = GetParam();
    (void)K;
    constexpr int64_t BATCH = 2;
    BlasCase test;
    auto aValues = ComplexValues(BATCH * M * N);
    auto xValues = ComplexValues(BATCH * N);
    std::vector<std::complex<float>> yValues(BATCH * M);
    SipSt::Tensor a;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(a.Create(aValues, {BATCH, M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(x.Create(xValues, {BATCH, N, 1}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {BATCH, M, 1}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCgemvBatchedPlan(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    const std::complex<float> alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
    ASSERT_EQ(AsdSip::asdBlasCgemvBatched(test.handle, AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, M, N, alpha, a.value,
                                          M, x.value, 1, beta, y.value, 1, BATCH),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    y.Read(yValues);
    std::vector<std::complex<double>> expected(BATCH * M);
    for (int64_t batch = 0; batch < BATCH; ++batch) {
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                // A 按 [BATCH, M, N] 行主序展开: A[b][i][j] = aValues[(b*M + i)*N + j]
                expected[batch * M + i] += std::complex<double>(aValues[(batch * M + i) * N + j]) *
                                           std::complex<double>(xValues[batch * N + j]);
            }
        }
    }
    ExpectNear(yValues, expected, 2e-4);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCgemvBatchedTrans, testing::ValuesIn(kBatchedSweepCases));

// ----------------------------------------------------------------------------
// hcgemv_batched
// ----------------------------------------------------------------------------
class TestBlasHcgemvBatchedPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasHcgemvBatchedPositive, Sweep)
{
    const auto [M, N, K] = GetParam();
    (void)K;
    constexpr int64_t BATCH = 2;
    BlasCase test;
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
                // A 行主序展开 (与 cgemv_batched 口径一致)
                expected[batch * M + i] += std::complex<double>(aFloat[(batch * M + i) * N + j]) *
                                           std::complex<double>(xFloat[batch * N + j]);
            }
        }
    }
    ExpectNear(HalfToFloat(yValues), expected, 2e-3);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasHcgemvBatchedPositive, testing::ValuesIn(kBatchedSweepCases));

// ----------------------------------------------------------------------------
// cgerc
// ----------------------------------------------------------------------------
class TestBlasCgercPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCgercPositive, Sweep)
{
    const auto [M, N, K] = GetParam();
    (void)K;
    BlasCase test;
    auto xValues = ComplexValues(M);
    auto yValues = ComplexValues(N, 1);
    auto aValues = ComplexValues(M * N, 2);
    auto expected = aValues;
    const std::complex<float> alpha{0.5f, 0.25f};
    SipSt::Tensor x;
    SipSt::Tensor y;
    SipSt::Tensor a;
    ASSERT_EQ(x.Create(xValues, {M}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(a.Create(aValues, {M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCgercPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCgerc(test.handle, M, N, alpha, x.value, 1, y.value, 1, a.value, M),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    a.Read(aValues);
    // A 按 [M, N] 行主序紧凑展开; lda 契约 == m (issue #484: kernel 仅放行 lda==m,
    // 方阵 m==n 时与文档行主序 lda=n 等价)
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            expected[i * N + j] += alpha * xValues[i] * std::conj(yValues[j]);
        }
    }
    ExpectNear(aValues, expected, 2e-4);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCgercPositive, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// colwise_mul / complex_mat_dot
// ----------------------------------------------------------------------------
class TestBlasColwiseMulPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasColwiseMulPositive, Sweep)
{
    const auto [M, N, K] = GetParam();
    (void)K;
    BlasCase test;
    auto matValues = ComplexValues(M * N);
    auto vecValues = ComplexValues(M, 1);
    std::vector<std::complex<float>> resultValues(M * N);
    SipSt::Tensor mat;
    SipSt::Tensor vec;
    SipSt::Tensor result;
    ASSERT_EQ(mat.Create(matValues, {M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(vec.Create(vecValues, {M}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(resultValues, {M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeColwiseMulPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasColwiseMul(test.handle, M, N, mat.value, vec.value, result.value),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    std::vector<std::complex<double>> expected(resultValues.size());
    for (size_t i = 0; i < resultValues.size(); ++i) {
        expected[i] = std::complex<double>(matValues[i]) * std::complex<double>(vecValues[i / N]);
    }
    ExpectNear(resultValues, expected, 2e-4);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasColwiseMulPositive, testing::ValuesIn(kSweepCases));

class TestBlasComplexMatDotPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasComplexMatDotPositive, Sweep)
{
    const auto [M, N, K] = GetParam();
    (void)K;
    BlasCase test;
    auto xValues = ComplexValues(M * N);
    auto yValues = ComplexValues(M * N, 1);
    std::vector<std::complex<float>> resultValues(M * N);
    SipSt::Tensor x;
    SipSt::Tensor y;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(xValues, {M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(resultValues, {M, N}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeComplexMatDotPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasComplexMatDot(test.handle, M, N, x.value, y.value, result.value),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    std::vector<std::complex<double>> expected(resultValues.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = std::complex<double>(xValues[i]) * std::complex<double>(yValues[i]);
    }
    ExpectNear(resultValues, expected, 2e-4);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasComplexMatDotPositive, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// ssyr / ssyr2
// ----------------------------------------------------------------------------
class TestBlasSsyr : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

namespace {
void ReferenceSsyr(int64_t n, const std::vector<float>& x, std::vector<float>& a, bool upper)
{
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const bool inside = upper ? (j >= i) : (j <= i);
            if (inside) {
                a[i * n + j] += x[i] * x[j];
            }
        }
    }
}
} // namespace

TEST_P(TestBlasSsyr, Sweep)
{
    const auto [n, unused1, unused2] = GetParam();
    (void)unused1;
    (void)unused2;
    BlasCase test;
    auto xComplex = ComplexValues(n);
    std::vector<float> xValues(n);
    for (int64_t i = 0; i < n; ++i) {
        xValues[i] = xComplex[i].real();
    }
    // A 行主序展开: a[i * n + j] (内核 nd2nz 行主序步进, UT gen_data 用 np.triu 同口径)
    std::vector<float> matrix(n * n, 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            matrix[i * n + j] = 0.25f * static_cast<float>((i + j) % 5);
        }
    }
    auto expected = matrix;
    const bool upper = (n % 2) == 0;
    ReferenceSsyr(n, xValues, expected, upper);
    SipSt::Tensor a;
    SipSt::Tensor x;
    ASSERT_EQ(a.Create(matrix, {n, n}, ACL_FLOAT), 0);
    ASSERT_EQ(x.Create(xValues, {n}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeSsyrPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSsyr(test.handle,
                                  upper ? AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER :
                                          AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_LOWER,
                                  n, 1.0f, x.value, 1, a.value, n),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    a.Read(matrix);
    ExpectNear(matrix, expected, 2e-4);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasSsyr, testing::ValuesIn(kSweepCases));

class TestBlasSsyr2 : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

namespace {
void ReferenceSsyr2(int64_t n, const std::vector<float>& x, const std::vector<float>& y, std::vector<float>& a,
                    bool upper)
{
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const bool inside = upper ? (j >= i) : (j <= i);
            if (inside) {
                a[i * n + j] += x[i] * y[j] + y[i] * x[j];
            }
        }
    }
}
} // namespace

TEST_P(TestBlasSsyr2, Sweep)
{
    const auto [n, unused1, unused2] = GetParam();
    (void)unused1;
    (void)unused2;
    BlasCase test;
    auto xComplex = ComplexValues(n);
    auto yComplex = ComplexValues(n, 1);
    std::vector<float> xValues(n);
    std::vector<float> yValues(n);
    for (int64_t i = 0; i < n; ++i) {
        xValues[i] = xComplex[i].real();
        yValues[i] = yComplex[i].real();
    }
    // A 行主序展开: a[i * n + j] (与 ssyr 同口径)
    std::vector<float> matrix(n * n, 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            matrix[i * n + j] = 0.25f * static_cast<float>((i + j) % 5);
        }
    }
    auto expected = matrix;
    const bool upper = (n % 2) == 0;
    ReferenceSsyr2(n, xValues, yValues, expected, upper);
    SipSt::Tensor a;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(a.Create(matrix, {n, n}, ACL_FLOAT), 0);
    ASSERT_EQ(x.Create(xValues, {n}, ACL_FLOAT), 0);
    ASSERT_EQ(y.Create(yValues, {n}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeSsyr2Plan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSsyr2(test.handle,
                                   upper ? AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER :
                                           AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_LOWER,
                                   n, 1.0f, x.value, 1, y.value, 1, a.value, n),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    a.Read(matrix);
    ExpectNear(matrix, expected, 2e-4);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasSsyr2, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// strmm: 4 组 (uplo, trans) 组合 x 5 组规模 = 20
// ----------------------------------------------------------------------------
class TestBlasStrmmPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

namespace {
// 与 UT StrmmGolden 同口径: A/B/C 全部行主序紧凑
// (A[row][col] = a[row * lda + col], B[k][j] = b[k * n + j], C[i][j] = c[i * n + j])
std::vector<float> ReferenceStrmm(char side, char uplo, char trans, int64_t m, int64_t n, const std::vector<float>& a,
                                  const std::vector<float>& b)
{
    std::vector<float> c(m * n, 0.0f);
    const int64_t lda = (side == 'L') ? m : n;
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double sum = 0.0;
            const int64_t kLen = (side == 'L') ? m : n;
            for (int64_t k = 0; k < kLen; ++k) {
                // op(A)[i][k](L) / op(A)[k][j](R) 对应的物理存储位置 (pr, pc):
                // trans='T' 时行列互换 (A^T 的 [i][k] 即原 A 的 [k][i])
                const int64_t idx = (side == 'L') ? i : j;
                const int64_t pr = (trans == 'T') ? k : idx;
                const int64_t pc = (trans == 'T') ? idx : k;
                // 三角裁剪按物理位置: 上三角 pc>=pr, 下三角 pc<=pr
                const bool in = (uplo == 'U') ? (pc >= pr) : (pc <= pr);
                if (!in) {
                    continue;
                }
                const float aElem = a[pr * lda + pc];
                const float bElem = (side == 'L') ? b[k * n + j] : b[i * n + k];
                sum += static_cast<double>(aElem) * static_cast<double>(bElem);
            }
            c[i * n + j] = static_cast<float>(sum);
        }
    }
    return c;
}
} // namespace

TEST_P(TestBlasStrmmPositive, SweepSideLeftUpperNoTrans)
{
    const auto [m, n, k] = GetParam();
    (void)k;
    constexpr float alpha = 1.5f;
    BlasCase test;
    // A 行主序 [m, m]: a[row * m + col], 上三角 col >= row
    std::vector<float> a(m * m, 0.0f);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = i; j < m; ++j) {
            a[i * m + j] = (i == j) ? 2.0f : 0.25f * static_cast<float>(j + 1);
        }
    }
    auto bComplex = ComplexValues(m * n);
    std::vector<float> b(m * n);
    for (int64_t i = 0; i < m * n; ++i) {
        b[i] = bComplex[i].real();
    }
    SipSt::Tensor aTensor;
    SipSt::Tensor bTensor;
    SipSt::Tensor cTensor;
    std::vector<float> cInit(m * n, 999.0f);
    ASSERT_EQ(aTensor.Create(a, {m, m}, ACL_FLOAT), 0);
    ASSERT_EQ(bTensor.Create(b, {m, n}, ACL_FLOAT), 0);
    ASSERT_EQ(cTensor.Create(cInit, {m, n}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeStrmmPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(
        AsdSip::asdBlasStrmm(test.handle, AsdSip::asdBlasSideMode_t::ASDBLAS_SIDE_LEFT,
                             AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                             AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, AsdSip::asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT,
                             m, n, alpha, aTensor.value, m, bTensor.value, m, cTensor.value, m),
        AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    cTensor.Read(cInit);
    auto expected = ReferenceStrmm('L', 'U', 'N', m, n, a, b);
    for (int64_t i = 0; i < m * n; ++i) {
        expected[i] *= alpha;
    }
    ExpectNear(cInit, expected, 2e-3);
}

TEST_P(TestBlasStrmmPositive, SweepSideLeftLowerTrans)
{
    const auto [m, n, k] = GetParam();
    (void)k;
    constexpr float alpha = 1.0f;
    BlasCase test;
    // A 行主序 [m, m]: a[row * m + col], 下三角 col <= row
    std::vector<float> a(m * m, 0.0f);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            a[i * m + j] = (i == j) ? 2.0f : 0.25f * static_cast<float>(j + 1);
        }
    }
    auto bComplex = ComplexValues(m * n);
    std::vector<float> b(m * n);
    for (int64_t i = 0; i < m * n; ++i) {
        b[i] = bComplex[i].real();
    }
    SipSt::Tensor aTensor;
    SipSt::Tensor bTensor;
    SipSt::Tensor cTensor;
    std::vector<float> cInit(m * n, 999.0f);
    ASSERT_EQ(aTensor.Create(a, {m, m}, ACL_FLOAT), 0);
    ASSERT_EQ(bTensor.Create(b, {m, n}, ACL_FLOAT), 0);
    ASSERT_EQ(cTensor.Create(cInit, {m, n}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeStrmmPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(
        AsdSip::asdBlasStrmm(test.handle, AsdSip::asdBlasSideMode_t::ASDBLAS_SIDE_LEFT,
                             AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_LOWER,
                             AsdSip::asdBlasOperation_t::ASDBLAS_OP_T, AsdSip::asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT,
                             m, n, alpha, aTensor.value, m, bTensor.value, m, cTensor.value, m),
        AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    cTensor.Read(cInit);
    auto expected = ReferenceStrmm('L', 'L', 'T', m, n, a, b);
    for (int64_t i = 0; i < m * n; ++i) {
        expected[i] *= alpha;
    }
    ExpectNear(cInit, expected, 2e-3);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasStrmmPositive, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// strmv / ctrmv
// ----------------------------------------------------------------------------
class TestBlasStrmvPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasStrmvPositive, Sweep)
{
    const auto [n, unused1, unused2] = GetParam();
    (void)unused1;
    (void)unused2;
    BlasCase test;
    std::vector<float> matrix(n * n, 0.0f);
    auto xComplex = ComplexValues(n);
    std::vector<float> xValues(n);
    for (int64_t i = 0; i < n; ++i) {
        xValues[i] = xComplex[i].real();
        for (int64_t j = i; j < n; ++j) {
            matrix[i + j * n] = (i == j) ? 2.0f : 0.25f * static_cast<float>(j + 1);
        }
    }
    auto expected = xValues;
    SipSt::Tensor a;
    SipSt::Tensor x;
    ASSERT_EQ(a.Create(matrix, {n, n}, ACL_FLOAT), 0);
    ASSERT_EQ(x.Create(xValues, {n}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeStrmvPlan(test.handle, AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                                           AsdSip::asdBlasOperation_t::ASDBLAS_OP_N, n),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasStrmv(test.handle, AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                                   AsdSip::asdBlasOperation_t::ASDBLAS_OP_N,
                                   AsdSip::asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, n, a.value, n, x.value, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    for (int64_t i = 0; i < n; ++i) {
        float sum = 0;
        for (int64_t j = i; j < n; ++j) {
            sum += matrix[i + j * n] * expected[j];
        }
        expected[i] = sum;
    }
    ExpectNear(xValues, expected, 2e-3);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasStrmvPositive, testing::ValuesIn(kSweepCases));

class TestBlasCtrmvPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCtrmvPositive, Sweep)
{
    const auto [n, unused1, unused2] = GetParam();
    (void)unused1;
    (void)unused2;
    BlasCase test;
    std::vector<std::complex<float>> matrix(n * n);
    auto xValues = ComplexValues(n);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = i; j < n; ++j) {
            matrix[i + j * n] = (i == j) ? std::complex<float>{2, 0} : std::complex<float>{0.25f, -0.125f};
        }
    }
    auto expected = xValues;
    SipSt::Tensor a;
    SipSt::Tensor x;
    ASSERT_EQ(a.Create(matrix, {n, n}, ACL_COMPLEX64), 0);
    ASSERT_EQ(x.Create(xValues, {n}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCtrmvPlan(test.handle, AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER, n),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCtrmv(test.handle, AsdSip::asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                                   AsdSip::asdBlasOperation_t::ASDBLAS_OP_N,
                                   AsdSip::asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, n, a.value, n, x.value, 1),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    for (int64_t i = 0; i < n; ++i) {
        std::complex<double> sum{};
        for (int64_t j = i; j < n; ++j) {
            sum += std::complex<double>(matrix[i + j * n]) * std::complex<double>(expected[j]);
        }
        expected[i] = static_cast<std::complex<float>>(sum);
    }
    ExpectNear(xValues, expected, 2e-3);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCtrmvPositive, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// 求逆族: smatinv_batched / hsmatinv_batched / cmatinv_batched / hcmatinv_batched
// ----------------------------------------------------------------------------
class TestBlasSmatinvBatchedPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t>> {};

TEST_P(TestBlasSmatinvBatchedPositive, Sweep)
{
    const auto [n, batch] = GetParam();
    BlasCase test;
    const auto matrix = DiagonalDominantMatrix(n, batch, 0);
    std::vector<float> inverse(matrix.size());
    SipSt::Tensor a;
    SipSt::Tensor ainv;
    ASSERT_EQ(a.Create(matrix, {batch, n, n}, ACL_FLOAT), 0);
    ASSERT_EQ(ainv.Create(inverse, {batch, n, n}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeSmatinvBatchedPlan(test.handle, n, batch), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSmatinvBatched(test.handle, n, a.value, n, ainv.value, n, nullptr, batch),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    ainv.Read(inverse);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                double value = 0.0;
                for (int64_t k = 0; k < n; ++k) {
                    value += static_cast<double>(matrix[(b * n + row) * n + k]) *
                             static_cast<double>(inverse[(b * n + k) * n + col]);
                }
                const double expected = row == col ? 1.0 : 0.0;
                ASSERT_LE(std::abs(value - expected), 2e-3)
                    << "n=" << n << " batch=" << b << " row=" << row << " col=" << col;
            }
        }
    }
}

TEST_P(TestBlasSmatinvBatchedPositive, HalfSweep)
{
    const auto [n, batch] = GetParam();
    BlasCase test;
    const auto matrix = DiagonalDominantMatrix(n, batch, 1);
    std::vector<op::fp16_t> matrixHalf;
    matrixHalf.reserve(matrix.size());
    for (float value : matrix) {
        matrixHalf.emplace_back(value);
    }
    std::vector<op::fp16_t> inverse(matrix.size());
    SipSt::Tensor a;
    SipSt::Tensor ainv;
    ASSERT_EQ(a.Create(matrixHalf, {batch, n, n}, ACL_FLOAT16), 0);
    ASSERT_EQ(ainv.Create(inverse, {batch, n, n}, ACL_FLOAT16), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeSmatinvBatchedPlan(test.handle, n, batch), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasHSmatinvBatched(test.handle, n, a.value, n, ainv.value, n, nullptr, batch),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    ainv.Read(inverse);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                double value = 0.0;
                for (int64_t k = 0; k < n; ++k) {
                    value += static_cast<double>(matrix[(b * n + row) * n + k]) *
                             static_cast<double>(static_cast<float>(inverse[(b * n + k) * n + col]));
                }
                const double expected = row == col ? 1.0 : 0.0;
                ASSERT_LE(std::abs(value - expected), 2e-2)
                    << "n=" << n << " batch=" << b << " row=" << row << " col=" << col;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasSmatinvBatchedPositive, testing::ValuesIn(kInvSweepCases));
INSTANTIATE_TEST_SUITE_P(HalfInv, TestBlasSmatinvBatchedPositive, testing::ValuesIn(kHalfInvSweepCases));

class TestBlasCmatinvBatchedPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t>> {};

TEST_P(TestBlasCmatinvBatchedPositive, Sweep)
{
    const auto [n, batch] = GetParam();
    BlasCase test;
    const auto matrix = DiagonalDominantComplexMatrix(n, batch, 0);
    std::vector<std::complex<float>> inverse(matrix.size());
    SipSt::Tensor a;
    SipSt::Tensor ainv;
    ASSERT_EQ(a.Create(matrix, {batch, n, n}, ACL_COMPLEX64), 0);
    ASSERT_EQ(ainv.Create(inverse, {batch, n, n}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCmatinvBatchedPlan(test.handle, n, batch), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCmatinvBatched(test.handle, n, a.value, n, ainv.value, n, nullptr, batch),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    ainv.Read(inverse);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                std::complex<double> value{};
                for (int64_t k = 0; k < n; ++k) {
                    value += std::complex<double>(matrix[(b * n + row) * n + k]) *
                             std::complex<double>(inverse[(b * n + k) * n + col]);
                }
                const std::complex<double> expected(row == col ? 1.0 : 0.0);
                ASSERT_LE(std::abs(value - expected), 2e-3)
                    << "n=" << n << " batch=" << b << " row=" << row << " col=" << col;
            }
        }
    }
}

TEST_P(TestBlasCmatinvBatchedPositive, HalfSweep)
{
    const auto [n, batch] = GetParam();
    BlasCase test;
    const auto matrix = DiagonalDominantComplexMatrix(n, batch, 1);
    const auto matrixHalf = FloatToHalf(matrix);
    std::vector<std::complex<op::fp16_t>> inverse(matrix.size());
    SipSt::Tensor a;
    SipSt::Tensor ainv;
    ASSERT_EQ(a.Create(matrixHalf, {batch, n, n}, ACL_COMPLEX32), 0);
    ASSERT_EQ(ainv.Create(inverse, {batch, n, n}, ACL_COMPLEX32), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeHCmatinvBatchedPlan(test.handle, n, batch), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasHCmatinvBatched(test.handle, n, a.value, n, ainv.value, n, nullptr, batch),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    ainv.Read(inverse);
    const auto inverseFloat = HalfToFloat(inverse);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                std::complex<double> value{};
                for (int64_t k = 0; k < n; ++k) {
                    value += std::complex<double>(matrix[(b * n + row) * n + k]) *
                             std::complex<double>(inverseFloat[(b * n + k) * n + col]);
                }
                const std::complex<double> expected(row == col ? 1.0 : 0.0);
                ASSERT_LE(std::abs(value - expected), 2e-2)
                    << "n=" << n << " batch=" << b << " row=" << row << " col=" << col;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCmatinvBatchedPositive, testing::ValuesIn(kInvSweepCases));
INSTANTIATE_TEST_SUITE_P(HalfInv, TestBlasCmatinvBatchedPositive, testing::ValuesIn(kHalfInvSweepCases));
