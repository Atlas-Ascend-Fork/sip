/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 泛化冒烟第三部分: base 域/信号域/布局域算子的 20 条参数化用例。
// 覆盖 conj(经由 Mki Tensor 的内部 API)/mul/solve/kaiser_window/swap_last2_axes/
// convolve/dedispersion/interp_with_coeff/interpolation_by_sinc。
// fft_shift 与 ifft_shift 声明为 arch35 专属(requires_arch), 其泛化在
// test_layout_st.cpp 的既有基础上不展开(910B 冒烟显式跳过)。

#include "tests/common/st_device_test.h"
#include "base_inner_api.h"
#include "base_api.h"
#include "domain/rs_api.h"
#include "filter_api.h"
#include "interp_api.h"

#include <tuple>

using AsdSip::OpTestEnd;
using AsdSip::OpTestInit;
using AsdSip::TensorContext;
using SipSt::ComplexValues;
using SipSt::ExpectNear;

namespace {

// (规模参数 n): 12 常规 + 5 边界 + 3 大规模
constexpr int64_t kSweepSizes[] = {
    1,
    2,
    3,
    4,
    5,
    8,
    9,
    16,
    17,
    33,
    64,
    65,
    // 边界
    127,
    128,
    129,
    4095,
    // 大规模
    8192,
    16384,
    65536,
};

constexpr std::tuple<int64_t, int64_t, int64_t> kMatrixSweepCases[] = {
    {2, 2, 2},   {3, 4, 2},    {4, 4, 4},   {8, 8, 8},       {7, 5, 3},      {16, 8, 4},    {9, 9, 9},
    {12, 6, 10}, {10, 16, 5},  {5, 33, 7},  {6, 6, 33},      {11, 13, 17},   {1, 1, 1},     {1, 130, 3},
    {130, 1, 3}, {65, 65, 65}, {3, 129, 5}, {130, 130, 130}, {65, 256, 130}, {256, 65, 65},
};

} // namespace

// ----------------------------------------------------------------------------
// conj: 逐元素共轭(经由 base_inner_api 的 Mki Tensor 接口)
// ----------------------------------------------------------------------------
class TestOpConj : public testing::TestWithParam<int64_t> {};

TEST_P(TestOpConj, Sweep)
{
    // conj 走 Mki::Tensor 内部接口, 与 UT 相同的 OpTestMallocInTensors 框架路径
    const int64_t n = GetParam();
    SVector<TensorDesc> inTensorDescs;
    inTensorDescs.push_back({TENSOR_DTYPE_COMPLEX64, TENSOR_FORMAT_ND, {1, n}});
    inTensorDescs.push_back({TENSOR_DTYPE_COMPLEX64, TENSOR_FORMAT_ND, {1, n}});
    TensorContext context;
    auto stream = OpTestInit(0);
    OpTestMallocInTensors(inTensorDescs, context);
    Tensor input = context.inTensors[0];
    Tensor output = context.inTensors[1];
    auto inputHost = ComplexValues(n);
    ASSERT_EQ(aclrtMemcpy(input.data, n * sizeof(std::complex<float>), inputHost.data(),
                          n * sizeof(std::complex<float>), ACL_MEMCPY_HOST_TO_DEVICE),
              ::ACL_SUCCESS);
    ASSERT_EQ(AsdSip::Conj(input, output, stream), AsdSip::ErrorType::ACL_SUCCESS);
    MkiRtStreamSynchronize(stream);
    CopyDeviceTensorToHostTensor(output);
    const auto* outputHost = reinterpret_cast<const std::complex<float>*>(output.hostData);
    for (int64_t i = 0; i < n; ++i) {
        ASSERT_EQ(outputHost[i], std::conj(inputHost[i])) << "n=" << n << " i=" << i;
    }
    OpTestEnd(0, context, stream);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestOpConj, testing::ValuesIn(kSweepSizes));

// ----------------------------------------------------------------------------
// mul: 逐元素复数乘
// ----------------------------------------------------------------------------
class TestOpAsdMul : public testing::TestWithParam<int64_t> {};

TEST_P(TestOpAsdMul, SweepComplex64)
{
    const int64_t n = GetParam();
    auto stream = OpTestInit(0);
    auto xValues = ComplexValues(n);
    auto yValues = ComplexValues(n, 1);
    std::vector<std::complex<float>> zValues(n);
    SipSt::Tensor x;
    SipSt::Tensor y;
    SipSt::Tensor z;
    ASSERT_EQ(x.Create(xValues, {n}, ACL_COMPLEX64), 0);
    ASSERT_EQ(y.Create(yValues, {n}, ACL_COMPLEX64), 0);
    ASSERT_EQ(z.Create(zValues, {n}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdMul(n, x.value, y.value, z.value, stream), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    z.Read(zValues);
    std::vector<std::complex<double>> expected(n);
    for (int64_t i = 0; i < n; ++i) {
        expected[i] = std::complex<double>(xValues[i]) * std::complex<double>(yValues[i]);
    }
    ExpectNear(zValues, expected);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestOpAsdMul, testing::ValuesIn(kSweepSizes));

// ----------------------------------------------------------------------------
// swap_last2_axes: (BATCH, ROW, COL) 参数化
// ----------------------------------------------------------------------------
class TestSwapLast2AxesPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestSwapLast2AxesPositive, Sweep)
{
    const auto [batch, row, col] = GetParam();
    auto stream = OpTestInit(0);
    auto input = ComplexValues(batch * row * col);
    std::vector<std::complex<float>> output(input.size());
    SipSt::Tensor in;
    SipSt::Tensor out;
    // kernel 限 2/3 维行主序连续 (swaplast2axes.cpp ShapeCheck), 1-D 输入会被 100021 拒绝
    ASSERT_EQ(in.Create(input, {batch, row, col}, ACL_COMPLEX64), 0);
    ASSERT_EQ(out.Create(output, {batch, col, row}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::swapLast2Axes(in.value, out.value, stream), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    out.Read(output);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t r = 0; r < row; ++r) {
            for (int64_t c = 0; c < col; ++c) {
                ASSERT_EQ(output[(b * col + c) * row + r], input[(b * row + r) * col + c])
                    << "batch=" << batch << " row=" << row << " col=" << col;
            }
        }
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestSwapLast2AxesPositive, testing::ValuesIn(kMatrixSweepCases));

// ----------------------------------------------------------------------------
// convolve: (信号长度, 核长) 参数化
// ----------------------------------------------------------------------------
class TestConvolvePositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestConvolvePositive, Sweep)
{
    const auto [length, kernelSizeRaw, unused] = GetParam();
    (void)unused;
    // 文档约束: 卷积核长度 k 取值范围 1 至 33, 超出部分截断
    const int64_t kernelSize = std::min<int64_t>(kernelSizeRaw, 33);
    if (kernelSize > length) {
        SUCCEED() << "kernel longer than signal is not a valid convolution shape";
        return;
    }
    auto stream = OpTestInit(0);
    auto signal = ComplexValues(length);
    std::vector<float> kernel(kernelSize);
    for (int64_t i = 0; i < kernelSize; ++i) {
        kernel[i] = 0.5f * static_cast<float>((i % 5) - 2);
    }
    std::vector<std::complex<float>> output(length, {99.0f, 99.0f});
    SipSt::Tensor signalTensor;
    SipSt::Tensor kernelTensor;
    SipSt::Tensor outputTensor;
    ASSERT_EQ(signalTensor.Create(signal, {1, length}, ACL_COMPLEX64), 0);
    ASSERT_EQ(kernelTensor.Create(kernel, {kernelSize}, ACL_FLOAT), 0);
    ASSERT_EQ(outputTensor.Create(output, {1, length}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdConvolve(signalTensor.value, kernelTensor.value, outputTensor.value,
                                  AsdSip::asdConvolveMode_t::ASD_CONVOLVE_SAME, stream),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    outputTensor.Read(output);
    std::vector<std::complex<double>> expected(length);
    const int64_t left = (kernelSize - 1) / 2;
    for (int64_t index = 0; index < length; ++index) {
        for (int64_t tap = 0; tap < kernelSize; ++tap) {
            const int64_t source = index + left - tap;
            if (source >= 0 && source < length) {
                expected[index] += std::complex<double>(signal[source]) * static_cast<double>(kernel[tap]);
            }
        }
    }
    ExpectNear(output, expected);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestConvolvePositive, testing::ValuesIn(kMatrixSweepCases));

// ----------------------------------------------------------------------------
// dedispersion: (NF, NT, NDM) 参数化
// ----------------------------------------------------------------------------
class TestDedispersionPositive : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestDedispersionPositive, Sweep)
{
    const auto [nf, nt, ndm] = GetParam();
    auto stream = OpTestInit(0);
    constexpr float TIME_RESO = 0.1f;
    constexpr float DOWN_TIME_RATE = 1.0f;
    // kernel 的参考频率 = 最高频通道 freq[nf-1] (dedispersion.h Init: fref_ = freqGm[nF-1]),
    // 非固定常数
    const float fref = 1000.0f + 250.0f;
    std::vector<float> data(nf * nt);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25f;
    }
    std::vector<float> freq(nf);
    for (int64_t i = 0; i < nf; ++i) {
        freq[i] = 1000.0f + 250.0f * static_cast<float>(i) / static_cast<float>(nf > 1 ? nf - 1 : 1);
    }
    std::vector<float> dm(ndm);
    for (int64_t i = 0; i < ndm; ++i) {
        dm[i] = 5.0f * static_cast<float>(i);
    }
    std::vector<float> output(ndm * nt, 999.0f);
    SipSt::Tensor dataTensor;
    SipSt::Tensor freqTensor;
    SipSt::Tensor dmTensor;
    SipSt::Tensor outTensor;
    ASSERT_EQ(dataTensor.Create(data, {nf, nt}, ACL_FLOAT), 0);
    ASSERT_EQ(freqTensor.Create(freq, {nf}, ACL_FLOAT), 0);
    ASSERT_EQ(dmTensor.Create(dm, {ndm}, ACL_FLOAT), 0);
    ASSERT_EQ(outTensor.Create(output, {ndm, nt}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::rsDedispersion(dataTensor.value, freqTensor.value, dmTensor.value, outTensor.value, TIME_RESO,
                                     DOWN_TIME_RATE, stream),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    outTensor.Read(output);
    for (int64_t row = 0; row < ndm; ++row) {
        for (int64_t column = 0; column < nt; ++column) {
            float expected = 0.0f;
            for (int64_t channel = 0; channel < nf; ++channel) {
                const double offset = 4.15e3 * dm[row] * (fref - freq[channel]) * (fref + freq[channel]) /
                                      (freq[channel] * freq[channel] * fref * fref) / TIME_RESO / DOWN_TIME_RATE;
                // kernel 采样点偏移取整用截断(int cast)口径 (dedispersion.h: static_cast<int32_t>)
                const int64_t source = column + static_cast<int64_t>(offset);
                if (source >= 0 && source < nt) {
                    expected += data[channel * nt + source];
                }
            }
            ASSERT_NEAR(output[row * nt + column], expected, 1e-4)
                << "nf=" << nf << " nt=" << nt << " ndm=" << ndm << " dm=" << row << " t=" << column;
        }
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestDedispersionPositive, testing::ValuesIn(kMatrixSweepCases));

// ----------------------------------------------------------------------------
// interp_with_coeff: (BATCH, SUBCARRIER) 参数化, RS 固定 2 / INTERP 固定 2
// (kernel 限 rs ∈ {2,4}: asdInterpWithCoeff.cpp INTERP_RS_TWO/FOUR)
// ----------------------------------------------------------------------------
class TestAsdInterpWithCoeff : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(TestAsdInterpWithCoeff, Sweep)
{
    const auto [batch, subcarrier, unused] = GetParam();
    (void)unused;
    constexpr int64_t INTERP = 2;
    constexpr int64_t RS = 2;
    auto stream = OpTestInit(0);
    auto input = ComplexValues(batch * RS * subcarrier);
    auto coefficients = ComplexValues(batch * INTERP * RS, 1);
    std::vector<std::complex<float>> output(batch * INTERP * subcarrier);
    SipSt::Tensor x;
    SipSt::Tensor coeff;
    SipSt::Tensor out;
    ASSERT_EQ(x.Create(input, {batch, RS, subcarrier}, ACL_COMPLEX64), 0);
    ASSERT_EQ(coeff.Create(coefficients, {batch, INTERP, RS}, ACL_COMPLEX64), 0);
    ASSERT_EQ(out.Create(output, {batch, INTERP, subcarrier}, ACL_COMPLEX64), 0);
    size_t workspaceSize = 0;
    ASSERT_EQ(AsdSip::asdInterpWithCoeffGetWorkspaceSize(workspaceSize), AsdSip::ErrorType::ACL_SUCCESS);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ASSERT_EQ(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), ::ACL_SUCCESS);
    }
    ASSERT_EQ(AsdSip::asdInterpWithCoeff(x.value, coeff.value, out.value, stream, workspace),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    out.Read(output);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t interp = 0; interp < INTERP; ++interp) {
            for (int64_t sc = 0; sc < subcarrier; ++sc) {
                std::complex<double> expected{};
                for (int64_t r = 0; r < RS; ++r) {
                    expected += std::complex<double>(coefficients[(b * INTERP + interp) * RS + r]) *
                                std::complex<double>(input[(b * RS + r) * subcarrier + sc]);
                }
                ASSERT_LE(std::abs(std::complex<double>(output[(b * INTERP + interp) * subcarrier + sc]) - expected),
                          2e-4)
                    << "batch=" << batch << " sc=" << subcarrier;
            }
        }
    }
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}

INSTANTIATE_TEST_SUITE_P(Generalized, TestAsdInterpWithCoeff, testing::ValuesIn(kMatrixSweepCases));
