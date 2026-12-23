/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 泛化冒烟: 每算子 20 条参数化精度用例(TEST_P Sweep)。
// 设计口径(与 cases.json 的 st_tests 声明一一对应):
//   /0~/12  常规规模: 覆盖多档 n(含 n=1 最小边界);
//   /13~/16 边界: 8*16384+2(超过单 tile 的对齐规模), 4095 非对齐奇数,
//                 8191/9999991(质数规模尾块);
//   /17~/19 大规模: 65536/131072 元素, 交叉验证多 tile 归约与多轮尾块。
// 向量族 kernel 当前仅支持 incx/incy == 1(swap.cpp/copy.cpp/cal.cpp 等显式拒绝
// 非约定步长), 故参数表全部取 inc=1, 依靠规模分布保证泛化覆盖。
// 参数表同时驱动 sdot/cdotu/cdotc/nrm2/asum/copy/swap/cal/iamax/csrot/caxpy 11 个
// 向量算子, 由各自的 INSTANTIATE_TEST_SUITE_P 生成 TestXxx.Sweep/0..19。

#include "tests/common/st_device_test.h"

#include <tuple>

using SipSt::BlasCase;
using SipSt::ComplexValues;
using SipSt::ExpectNear;

namespace {

// (n, incx, incy): 13 常规 + 4 边界 + 3 大规模 = 20 组, inc 恒 1(kernel 约束)
constexpr std::tuple<int64_t, int64_t, int64_t> kSweepCases[] = {
    // 常规规模
    {7, 1, 1},
    {8, 1, 1},
    {16, 1, 1},
    {31, 1, 1},
    {33, 1, 1},
    {64, 1, 1},
    {65, 1, 1},
    {100, 1, 1},
    {128, 1, 1},
    {257, 1, 1},
    {1000, 1, 1},
    {4096, 1, 1},
    {1, 1, 1}, // 最小
    // 边界
    {8 * 16384 + 2, 1, 1}, // 对齐规模+尾数
    {4095, 1, 1},          // 非对齐奇数
    {8191, 1, 1},          // 质数(2^13-1) 尾块
    {9997, 1, 1},          // 质数非对齐
    // 大规模
    {65536, 1, 1},
    {131072, 1, 1},
    {131072 + 7, 1, 1},
};

int64_t PaddedLength(int64_t count, int64_t inc) { return count * inc; }

} // namespace

// ----------------------------------------------------------------------------
// dot 族: sdot / cdotu / cdotc
// sdot 为实数点积(x/y/result 均 FLOAT); cdotu/cdotc 为复数(COMPLEX64)
// ----------------------------------------------------------------------------
class TestBlasSdot : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasSdot, Sweep)
{
    const auto [n, incx, incy] = GetParam();
    BlasCase test;
    auto xComplex = ComplexValues(PaddedLength(n, incx));
    auto yComplex = ComplexValues(PaddedLength(n, incy), 1);
    std::vector<float> xValues(xComplex.size());
    std::vector<float> yValues(yComplex.size());
    for (size_t i = 0; i < xComplex.size(); ++i) {
        xValues[i] = xComplex[i].real();
    }
    for (size_t i = 0; i < yComplex.size(); ++i) {
        yValues[i] = yComplex[i].real();
    }
    std::vector<float> resultValues(1);
    SipSt::Tensor x;
    SipSt::Tensor y;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(y.Create(yValues, {static_cast<int64_t>(yValues.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(result.Create(resultValues, {1}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeDotPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSdot(test.handle, n, x.value, incx, y.value, incy, result.value),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    double expected = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        expected += static_cast<double>(xValues[i * incx]) * static_cast<double>(yValues[i * incy]);
    }
    ASSERT_TRUE(std::isfinite(resultValues[0])) << "n=" << n;
    ASSERT_LE(std::abs(resultValues[0] - static_cast<float>(expected)), 2e-4 * (1.0 + std::abs(expected))) << "n=" << n;
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasSdot, testing::ValuesIn(kSweepCases));

class TestBlasCdotu : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCdotu, Sweep)
{
    const auto [n, incx, incy] = GetParam();
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    auto yValues = ComplexValues(PaddedLength(n, incy), 1);
    std::vector<std::complex<float>> resultValues(1);
    SipSt::Tensor x;
    SipSt::Tensor y;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {static_cast<int64_t>(yValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(resultValues, {1}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeDotPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCdotu(test.handle, n, x.value, incx, y.value, incy, result.value),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    std::complex<double> expected{};
    for (int64_t i = 0; i < n; ++i) {
        expected += std::complex<double>(xValues[i * incx]) * std::complex<double>(yValues[i * incy]);
    }
    ExpectNear(resultValues, std::vector<std::complex<float>>{static_cast<std::complex<float>>(expected)});
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCdotu, testing::ValuesIn(kSweepCases));

class TestBlasCdotc : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCdotc, Sweep)
{
    const auto [n, incx, incy] = GetParam();
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    auto yValues = ComplexValues(PaddedLength(n, incy), 1);
    std::vector<std::complex<float>> resultValues(1);
    SipSt::Tensor x;
    SipSt::Tensor y;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {static_cast<int64_t>(yValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(resultValues, {1}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeDotPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCdotc(test.handle, n, x.value, incx, y.value, incy, result.value),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    std::complex<double> expected{};
    for (int64_t i = 0; i < n; ++i) {
        expected += std::conj(std::complex<double>(xValues[i * incx])) * std::complex<double>(yValues[i * incy]);
    }
    ExpectNear(resultValues, std::vector<std::complex<float>>{static_cast<std::complex<float>>(expected)});
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCdotc, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// nrm2 族: snrm2 / scnrm2
// ----------------------------------------------------------------------------
class TestBlasSnrm2 : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasSnrm2, Sweep)
{
    const auto [n, incx, incy] = GetParam();
    (void)incy;
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    std::vector<float> input(xValues.size());
    for (size_t i = 0; i < xValues.size(); ++i) {
        input[i] = xValues[i].real();
    }
    std::vector<float> resultValues(1);
    SipSt::Tensor x;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(input, {static_cast<int64_t>(input.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(result.Create(resultValues, {1}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeNrm2Plan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSnrm2(test.handle, n, x.value, incx, result.value), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    double expected = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        expected += static_cast<double>(input[i * incx]) * input[i * incx];
    }
    expected = std::sqrt(expected);
    // 期望值走双精度累加后开根, 精度差在容差内
    ASSERT_LE(std::abs(resultValues[0] - static_cast<float>(expected)), 2e-4 * (1.0 + expected)) << "n=" << n;
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasSnrm2, testing::ValuesIn(kSweepCases));

class TestBlasScnrm2 : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasScnrm2, Sweep)
{
    const auto [n, incx, incy] = GetParam();
    (void)incy;
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    std::vector<float> resultValues(1);
    SipSt::Tensor x;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(resultValues, {1}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeNrm2Plan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasScnrm2(test.handle, n, x.value, incx, result.value), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    double expected = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        expected += std::norm(xValues[i * incx]);
    }
    expected = std::sqrt(expected);
    ASSERT_LE(std::abs(resultValues[0] - static_cast<float>(expected)), 2e-4 * (1.0 + expected)) << "n=" << n;
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasScnrm2, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// asum 族: sasum / scasum
// ----------------------------------------------------------------------------
class TestBlasAsumPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasAsumPositive, SasumSweep)
{
    const auto [n, incx, incy] = GetParam();
    (void)incy;
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    std::vector<float> input(xValues.size());
    for (size_t i = 0; i < xValues.size(); ++i) {
        input[i] = xValues[i].real();
    }
    std::vector<float> resultValues(1);
    SipSt::Tensor x;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(input, {static_cast<int64_t>(input.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(result.Create(resultValues, {1}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeAsumPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSasum(test.handle, n, x.value, incx, result.value), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    double expected = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        expected += std::abs(input[i * incx]);
    }
    ASSERT_LE(std::abs(resultValues[0] - static_cast<float>(expected)), 2e-4 * (1.0 + expected)) << "n=" << n;
}

TEST_P(TestBlasAsumPositive, ScasumSweep)
{
    const auto [n, incx, incy] = GetParam();
    (void)incy;
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    std::vector<float> resultValues(1);
    SipSt::Tensor x;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(resultValues, {1}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeAsumPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasScasum(test.handle, n, x.value, incx, result.value), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    double expected = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        expected += std::abs(xValues[i * incx].real()) + std::abs(xValues[i * incx].imag());
    }
    ASSERT_LE(std::abs(resultValues[0] - static_cast<float>(expected)), 2e-4 * (1.0 + expected)) << "n=" << n;
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasAsumPositive, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// copy 族: scopy / ccopy
// ----------------------------------------------------------------------------
class TestBlasScopy : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasScopy, Sweep)
{
    const auto [n, incx, incy] = GetParam();
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    std::vector<float> input(xValues.size());
    for (size_t i = 0; i < xValues.size(); ++i) {
        input[i] = xValues[i].real();
    }
    std::vector<float> output(PaddedLength(n, incy), 999.0f);
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(input, {static_cast<int64_t>(input.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(y.Create(output, {static_cast<int64_t>(output.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCopyPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasScopy(test.handle, n, x.value, incx, y.value, incy), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    y.Read(output);
    for (int64_t i = 0; i < n; ++i) {
        ASSERT_EQ(output[i * incy], input[i * incx]) << "n=" << n << " i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasScopy, testing::ValuesIn(kSweepCases));

class TestBlasCcopy : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCcopy, Sweep)
{
    const auto [n, incx, incy] = GetParam();
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    auto yValues = ComplexValues(PaddedLength(n, incy), 1);
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {static_cast<int64_t>(yValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCopyPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCcopy(test.handle, n, x.value, incx, y.value, incy), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    y.Read(yValues);
    for (int64_t i = 0; i < n; ++i) {
        ASSERT_EQ(yValues[i * incy], xValues[i * incx]) << "n=" << n << " i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCcopy, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// swap 族: sswap / cswap
// ----------------------------------------------------------------------------
class TestBlasSwapPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasSwapPositive, SswapSweep)
{
    const auto [n, incx, incy] = GetParam();
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    auto yValues = ComplexValues(PaddedLength(n, incy), 1);
    std::vector<float> inputX(xValues.size());
    std::vector<float> inputY(yValues.size());
    for (size_t i = 0; i < xValues.size(); ++i) {
        inputX[i] = xValues[i].real();
    }
    for (size_t i = 0; i < yValues.size(); ++i) {
        inputY[i] = yValues[i].real();
    }
    const auto expectedX = inputY; // 交换后 x 的新值 = y 的旧值
    const auto expectedY = inputX;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(inputX, {static_cast<int64_t>(inputX.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(y.Create(inputY, {static_cast<int64_t>(inputY.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeSwapPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSswap(test.handle, n, x.value, incx, y.value, incy), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(inputX);
    y.Read(inputY);
    for (int64_t i = 0; i < n; ++i) {
        ASSERT_EQ(inputX[i * incx], expectedX[i * incy]) << "n=" << n << " i=" << i;
        ASSERT_EQ(inputY[i * incy], expectedY[i * incx]) << "n=" << n << " i=" << i;
    }
}

TEST_P(TestBlasSwapPositive, CswapSweep)
{
    const auto [n, incx, incy] = GetParam();
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    auto yValues = ComplexValues(PaddedLength(n, incy), 1);
    const auto expectedX = yValues;
    const auto expectedY = xValues;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {static_cast<int64_t>(yValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeSwapPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCswap(test.handle, n, x.value, incx, y.value, incy), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    y.Read(yValues);
    for (int64_t i = 0; i < n; ++i) {
        ASSERT_EQ(xValues[i * incx], expectedX[i * incx]) << "n=" << n << " i=" << i;
        ASSERT_EQ(yValues[i * incy], expectedY[i * incy]) << "n=" << n << " i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasSwapPositive, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// cal 族: sscal / csscal / cscal
// ----------------------------------------------------------------------------
class TestBlasCalPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCalPositive, SscalSweep)
{
    const auto [n, incx, incy] = GetParam();
    (void)incy;
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    std::vector<float> input(xValues.size());
    for (size_t i = 0; i < xValues.size(); ++i) {
        input[i] = xValues[i].real();
    }
    const float alpha = -2.5f;
    SipSt::Tensor x;
    ASSERT_EQ(x.Create(input, {static_cast<int64_t>(input.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCalPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasSscal(test.handle, n, alpha, x.value, incx), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(input);
    for (int64_t i = 0; i < n; ++i) {
        ASSERT_NEAR(input[i * incx], alpha * xValues[i * incx].real(), 2e-4) << "n=" << n << " i=" << i;
    }
}

TEST_P(TestBlasCalPositive, CsscalSweep)
{
    const auto [n, incx, incy] = GetParam();
    (void)incy;
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    const float alpha = 1.5f;
    SipSt::Tensor x;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCalPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCsscal(test.handle, n, alpha, x.value, incx), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    for (int64_t i = 0; i < n; ++i) {
        const auto expected = alpha * ComplexValues(PaddedLength(n, incx))[i * incx];
        ASSERT_NEAR(xValues[i * incx].real(), expected.real(), 2e-4) << "n=" << n << " i=" << i;
        ASSERT_NEAR(xValues[i * incx].imag(), expected.imag(), 2e-4) << "n=" << n << " i=" << i;
    }
}

TEST_P(TestBlasCalPositive, CscalSweep)
{
    const auto [n, incx, incy] = GetParam();
    (void)incy;
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    const auto original = xValues;
    const std::complex<float> alpha{0.5f, -0.25f};
    SipSt::Tensor x;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCalPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCscal(test.handle, n, alpha, x.value, incx), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    for (int64_t i = 0; i < n; ++i) {
        const std::complex<double> expected = std::complex<double>(alpha) * std::complex<double>(original[i * incx]);
        ASSERT_LE(std::abs(std::complex<double>(xValues[i * incx]) - expected), 2e-4 * (1.0 + std::abs(expected)))
            << "n=" << n << " i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCalPositive, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// iamax 族: isamax / icamax (返回 int32 结果)
// ----------------------------------------------------------------------------
class TestBlasIamaxFunc : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasIamaxFunc, IsamaxSweep)
{
    const auto [n, incx, incy] = GetParam();
    (void)incy;
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    std::vector<float> input(xValues.size());
    for (size_t i = 0; i < xValues.size(); ++i) {
        input[i] = xValues[i].real() + 5.0f;
    }
    // 放置一个显著最大值在半程位置, 避免全零/并列歧义
    const int64_t maxIndex = n / 2;
    input[maxIndex * incx] = 1000.0f;
    std::vector<int32_t> resultValues(1, -1);
    SipSt::Tensor x;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(input, {static_cast<int64_t>(input.size())}, ACL_FLOAT), 0);
    ASSERT_EQ(result.Create(resultValues, {1}, ACL_INT32), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeIamaxPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasIsamax(test.handle, n, x.value, incx, result.value), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    // iamax 族返回 1-based 索引(文档: 输入 [3,4,4,3] 输出 2; UT golden 期望 6)
    ASSERT_EQ(resultValues[0], maxIndex + 1) << "n=" << n;
}

TEST_P(TestBlasIamaxFunc, IcamaxSweep)
{
    const auto [n, incx, incy] = GetParam();
    (void)incy;
    BlasCase test;
    auto xValues = ComplexValues(PaddedLength(n, incx));
    for (auto& value : xValues) {
        value += std::complex<float>{5.0f, 5.0f};
    }
    const int64_t maxIndex = n / 2;
    xValues[maxIndex * incx] = {1000.0f, 0.0f};
    std::vector<int32_t> resultValues(1, -1);
    SipSt::Tensor x;
    SipSt::Tensor result;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(result.Create(resultValues, {1}, ACL_INT32), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeIamaxPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasIcamax(test.handle, n, x.value, incx, result.value), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    result.Read(resultValues);
    // 同上: 1-based
    ASSERT_EQ(resultValues[0], maxIndex + 1) << "n=" << n;
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasIamaxFunc, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// csrot
// ----------------------------------------------------------------------------
class TestBlasCsrotPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCsrotPositive, Sweep)
{
    const auto [n, incx, incy] = GetParam();
    BlasCase test;
    const auto xInput = ComplexValues(PaddedLength(n, incx));
    const auto yInput = ComplexValues(PaddedLength(n, incy), 1);
    auto xValues = xInput;
    auto yValues = yInput;
    constexpr float C = 0.6f;
    constexpr float S = 0.8f;
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(xValues, {static_cast<int64_t>(xValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {static_cast<int64_t>(yValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeRotPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCsrot(test.handle, n, x.value, incx, y.value, incy, C, S), AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    x.Read(xValues);
    y.Read(yValues);
    for (int64_t i = 0; i < n; ++i) {
        const std::complex<double> expectedX = static_cast<double>(C) * std::complex<double>(xInput[i * incx]) +
                                               static_cast<double>(S) * std::complex<double>(yInput[i * incy]);
        const std::complex<double> expectedY = static_cast<double>(C) * std::complex<double>(yInput[i * incy]) -
                                               static_cast<double>(S) * std::complex<double>(xInput[i * incx]);
        ASSERT_LE(std::abs(std::complex<double>(xValues[i * incx]) - expectedX), 2e-4 * (1.0 + std::abs(expectedX)))
            << "n=" << n << " i=" << i;
        ASSERT_LE(std::abs(std::complex<double>(yValues[i * incy]) - expectedY), 2e-4 * (1.0 + std::abs(expectedY)))
            << "n=" << n << " i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCsrotPositive, testing::ValuesIn(kSweepCases));

// ----------------------------------------------------------------------------
// caxpy
// ----------------------------------------------------------------------------
class TestBlasCaxpyPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestBlasCaxpyPositive, Sweep)
{
    const auto [n, incx, incy] = GetParam();
    BlasCase test;
    const auto xInput = ComplexValues(PaddedLength(n, incx));
    const auto yInput = ComplexValues(PaddedLength(n, incy), 1);
    auto yValues = yInput;
    const std::complex<float> alpha{0.5f, -0.25f};
    SipSt::Tensor x;
    SipSt::Tensor y;
    ASSERT_EQ(x.Create(xInput, {static_cast<int64_t>(xInput.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {static_cast<int64_t>(yValues.size())}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdBlasMakeCaxpyPlan(test.handle), AsdSip::ErrorType::ACL_SUCCESS);
    test.SetStream();
    ASSERT_EQ(AsdSip::asdBlasCaxpy(test.handle, n, alpha, x.value, incx, y.value, incy),
              AsdSip::ErrorType::ACL_SUCCESS);
    test.Sync();
    y.Read(yValues);
    for (int64_t i = 0; i < n; ++i) {
        const std::complex<double> expected = std::complex<double>(yInput[i * incy]) +
                                              std::complex<double>(alpha) * std::complex<double>(xInput[i * incx]);
        ASSERT_LE(std::abs(std::complex<double>(yValues[i * incy]) - expected), 2e-4 * (1.0 + std::abs(expected)))
            << "n=" << n << " i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestBlasCaxpyPositive, testing::ValuesIn(kSweepCases));
