/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 泛化冒烟第四部分: base 域 kaiser_window 与 solve 的 20 条参数化用例。
// FFT 2d/3d/istft 的泛化策略不同: 这些算子的 UT 正例池里有大量多样形状的真实
// 执行用例(2d 7 条, 3d 3 条, istft 4 条), cases.json 直接引用它们而非在此重写
// 参考 DFT(逐元素 O(n^2) 参考在 256x256 规模上不可行); fft_c2c_1d/c2r/r2c 同理
// 复用 UT 池 19 条。本文件只承载无法从 UT 池凑齐的 kaiser_window 与 solve。

#include "tests/common/st_device_test.h"
#include "base_api.h"

#include <tuple>

using AsdSip::OpTestEnd;
using AsdSip::OpTestInit;
using AsdSip::TensorContext;
using SipSt::ComplexValues;

#include <cmath>
#include <utility>

namespace {

// kaiser_window: (length, periodic, beta)
constexpr std::tuple<int64_t, int, double> kKaiserSweepCases[] = {
    {1, 0, 0.0}, {1, 1, 0.0}, {2, 0, 1.0},  {2, 1, 1.0},  {3, 0, 2.0},   {3, 1, 2.0},   {4, 0, 3.0},
    {4, 1, 3.0}, {5, 0, 4.0}, {5, 1, 4.0},  {6, 0, 5.0},  {6, 1, 5.0},   {7, 0, 6.0},   {7, 1, 6.0},
    {8, 0, 7.0}, {8, 1, 7.0}, {16, 0, 8.0}, {16, 1, 8.0}, {33, 0, 12.0}, {33, 1, 12.0},
};

// solve: n*n 方程组规模 (kernel 限 ACL_FLOAT + [batch,n,n] 3D + n∈[2,256], 故 n>=2 且含
// 批量维参数第二位; batch=1 最小组合与 n 下界已并入)
constexpr std::tuple<int64_t, int64_t, int64_t> kSolveSweepCases[] = {
    {2, 1, 1},  {3, 1, 1},  {4, 1, 1},  {5, 1, 1},  {7, 1, 1},  {8, 1, 1},  {9, 2, 1},
    {11, 1, 1}, {13, 2, 1}, {16, 1, 1}, {17, 1, 1}, {19, 3, 1}, {21, 1, 1}, {23, 2, 1},
    {31, 1, 1}, {33, 1, 1}, {31, 4, 1}, {64, 1, 1}, {33, 2, 1}, {64, 3, 1},
};

} // namespace

// ----------------------------------------------------------------------------
// kaiser_window: (length, periodic, beta) 参数化
// ----------------------------------------------------------------------------
class TestKaiserWindowValues : public testing::TestWithParam<std::tuple<int64_t, int, double>> {};

namespace {
double BesselI0(double x)
{
    // 修正贝塞尔 I0 的级数展开, |x|<=12 时精度 < 1e-12
    double sum = 1.0;
    double term = 1.0;
    for (int k = 1; k < 60; ++k) {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        if (term < 1e-18) {
            break;
        }
    }
    return sum;
}
} // namespace

TEST_P(TestKaiserWindowValues, Sweep)
{
    const auto [length, periodic, beta] = GetParam();
    auto stream = OpTestInit(0);
    size_t workspaceSize = 0;
    ASSERT_EQ(AsdSip::asdKaiserWindowGetWorkspaceSize(&workspaceSize), AsdSip::ErrorType::ACL_SUCCESS);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ASSERT_EQ(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), ::ACL_SUCCESS);
    }
    std::vector<float> output(length, 999.0f);
    SipSt::Tensor out;
    ASSERT_EQ(out.Create(output, {length}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::asdKaiserWindow(out.value, length, periodic != 0, beta, stream, workspace),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    out.Read(output);
    // 参考: np.kaiser / scipy kaiser 窗标准定义 I0(beta*sqrt(1-((2i/(n-1))-1)^2))/I0(beta)
    const int64_t n = length;
    const double denom = BesselI0(beta);
    for (int64_t i = 0; i < n; ++i) {
        double expected;
        if (n == 1) {
            expected = 1.0;
        } else {
            // periodic 时按 np.kaiser(n, beta) 的取样偏移: 等价于 symmetric(n+1) 去尾
            const double m = periodic ? n : n - 1;
            const double ratio = 2.0 * static_cast<double>(i) / m - 1.0;
            expected = BesselI0(beta * std::sqrt(std::max(0.0, 1.0 - ratio * ratio))) / denom;
        }
        ASSERT_NEAR(output[i], static_cast<float>(expected), 2e-4)
            << "length=" << length << " periodic=" << periodic << " beta=" << beta << " i=" << i;
    }
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestKaiserWindowValues, testing::ValuesIn(kKaiserSweepCases));

// ----------------------------------------------------------------------------
// solve: (n, _, _) 参数化, 高斯消元参考
// ----------------------------------------------------------------------------
class TestOpSolve : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

namespace {
// host fp32 高斯消元(带部分主元) golden, 与 UT HostSolveGolden 同口径:
// a/b/x 均为行主序 [batch, n, (n|nrhs)] 的展平缓冲
void SolveHost(const std::vector<float>& a, const std::vector<float>& b, int64_t batch, int64_t n, int64_t nrhs,
               std::vector<float>& x)
{
    x.assign(static_cast<size_t>(batch * n * nrhs), 0.0f);
    std::vector<float> aw(a);
    std::vector<float> bw(b);
    for (int64_t mi = 0; mi < batch; ++mi) {
        float* A = aw.data() + mi * n * n;
        float* B = bw.data() + mi * n * nrhs;
        float* X = x.data() + mi * n * nrhs;
        for (int64_t k = 0; k < n; ++k) {
            int64_t p = k;
            float best = std::fabs(A[k * n + k]);
            for (int64_t r = k + 1; r < n; ++r) {
                const float v = std::fabs(A[r * n + k]);
                if (v > best) {
                    best = v;
                    p = r;
                }
            }
            if (p != k) {
                for (int64_t c = 0; c < n; ++c) {
                    std::swap(A[k * n + c], A[p * n + c]);
                }
                for (int64_t c = 0; c < nrhs; ++c) {
                    std::swap(B[k * nrhs + c], B[p * nrhs + c]);
                }
            }
            for (int64_t r = k + 1; r < n; ++r) {
                const float f = A[r * n + k] / A[k * n + k];
                if (f == 0.0f) {
                    continue;
                }
                for (int64_t c = k; c < n; ++c) {
                    A[r * n + c] -= f * A[k * n + c];
                }
                for (int64_t c = 0; c < nrhs; ++c) {
                    B[r * nrhs + c] -= f * B[k * nrhs + c];
                }
            }
        }
        for (int64_t k = n - 1; k >= 0; --k) {
            for (int64_t c = 0; c < nrhs; ++c) {
                float s = B[k * nrhs + c];
                for (int64_t j = k + 1; j < n; ++j) {
                    s -= A[k * n + j] * X[j * nrhs + c];
                }
                X[k * nrhs + c] = s / A[k * n + k];
            }
        }
    }
}
} // namespace

TEST_P(TestOpSolve, Sweep)
{
    const auto [n, batch, unused] = GetParam();
    (void)unused;
    constexpr int64_t NRHS = 1;
    auto stream = OpTestInit(0);
    // kernel 限 ACL_FLOAT + [batch,n,n]/[batch,n,nrhs] 3D + n∈[2,256] (core/base/solve.cpp)
    // 行主序对角占优矩阵保证消元稳定
    std::vector<float> a(static_cast<size_t>(batch * n * n));
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                a[(b * n + row) * n + col] = (row == col) ? 4.0f :
                                                            0.03125f * static_cast<float>(((row + col + b) % 3) + 1);
            }
        }
    }
    std::vector<float> bVec(static_cast<size_t>(batch * n * NRHS));
    for (size_t i = 0; i < bVec.size(); ++i) {
        bVec[i] = 0.125f * static_cast<float>(i % 7) - 0.375f;
    }
    std::vector<float> x(bVec.size());
    SipSt::Tensor aTensor;
    SipSt::Tensor bTensor;
    SipSt::Tensor xTensor;
    ASSERT_EQ(aTensor.Create(a, {batch, n, n}, ACL_FLOAT), 0);
    ASSERT_EQ(bTensor.Create(bVec, {batch, n, NRHS}, ACL_FLOAT), 0);
    ASSERT_EQ(xTensor.Create(x, {batch, n, NRHS}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::solve(aTensor.value, bTensor.value, xTensor.value, stream), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    xTensor.Read(x);
    std::vector<float> expected;
    SolveHost(a, bVec, batch, n, NRHS, expected);
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_LE(std::fabs(x[i] - expected[i]), 2e-3 * (1.0 + std::fabs(expected[i])))
            << "n=" << n << " batch=" << batch << " i=" << i;
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestOpSolve, testing::ValuesIn(kSolveSweepCases));
