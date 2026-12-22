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
#include "domain/rs_api.h"
#include "filter_api.h"
#include "interp_api.h"

using AsdSip::OpTestEnd;
using AsdSip::OpTestInit;
using AsdSip::TensorContext;
using SipSt::ComplexValues;
using SipSt::ExpectNear;

TEST(TestConvolvePositive, ComplexGolden)
{
    auto stream = OpTestInit(0);
    constexpr int64_t LENGTH = 12;
    constexpr int64_t KERNEL = 3;
    auto signal = ComplexValues(LENGTH);
    std::vector<float> kernel{0.5f, -1.0f, 0.25f};
    std::vector<std::complex<float>> output(LENGTH, {99.0f, 99.0f});
    SipSt::Tensor signalTensor;
    SipSt::Tensor kernelTensor;
    SipSt::Tensor outputTensor;
    ASSERT_EQ(signalTensor.Create(signal, {1, LENGTH}, ACL_COMPLEX64), 0);
    ASSERT_EQ(kernelTensor.Create(kernel, {KERNEL}, ACL_FLOAT), 0);
    ASSERT_EQ(outputTensor.Create(output, {1, LENGTH}, ACL_COMPLEX64), 0);
    ASSERT_EQ(AsdSip::asdConvolve(signalTensor.value, kernelTensor.value, outputTensor.value,
                                  AsdSip::asdConvolveMode_t::ASD_CONVOLVE_SAME, stream),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    outputTensor.Read(output);
    std::vector<std::complex<double>> expected(LENGTH);
    const int64_t left = (KERNEL - 1) / 2;
    for (int64_t index = 0; index < LENGTH; ++index) {
        for (int64_t tap = 0; tap < KERNEL; ++tap) {
            const int64_t source = index + left - tap;
            if (source >= 0 && source < LENGTH) {
                expected[index] += std::complex<double>(signal[source]) * static_cast<double>(kernel[tap]);
            }
        }
    }
    ExpectNear(output, expected);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestDedispersionPositive, MatchesHostDelayAndSum)
{
    auto stream = OpTestInit(0);
    constexpr int64_t NF = 3;
    constexpr int64_t NT = 16;
    constexpr int64_t NDM = 2;
    constexpr float TIME_RESO = 0.1f;
    constexpr float DOWN_TIME_RATE = 1.0f;
    constexpr float FREF = 1500.0f;
    std::vector<float> data(NF * NT), freq{1000.0f, 1250.0f, 1500.0f}, dm{0.0f, 10.0f};
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25f;
    }
    std::vector<float> output(NDM * NT, 999.0f);
    SipSt::Tensor dataTensor;
    SipSt::Tensor freqTensor;
    SipSt::Tensor dmTensor;
    SipSt::Tensor outTensor;
    ASSERT_EQ(dataTensor.Create(data, {NF, NT}, ACL_FLOAT), 0);
    ASSERT_EQ(freqTensor.Create(freq, {NF}, ACL_FLOAT), 0);
    ASSERT_EQ(dmTensor.Create(dm, {NDM}, ACL_FLOAT), 0);
    ASSERT_EQ(outTensor.Create(output, {NDM, NT}, ACL_FLOAT), 0);
    ASSERT_EQ(AsdSip::rsDedispersion(dataTensor.value, freqTensor.value, dmTensor.value, outTensor.value, TIME_RESO,
                                     DOWN_TIME_RATE, stream),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ::ACL_SUCCESS);
    outTensor.Read(output);
    for (int64_t row = 0; row < NDM; ++row) {
        for (int64_t column = 0; column < NT; ++column) {
            float expected = 0.0f;
            for (int64_t channel = 0; channel < NF; ++channel) {
                const double offset = 4.15e3 * dm[row] * (FREF - freq[channel]) * (FREF + freq[channel]) /
                                      (freq[channel] * freq[channel] * FREF * FREF) / TIME_RESO / DOWN_TIME_RATE;
                const int64_t source = column + static_cast<int64_t>(std::lround(offset));
                if (source >= 0 && source < NT) {
                    expected += data[channel * NT + source];
                }
            }
            ASSERT_NEAR(output[row * NT + column], expected, 1e-5) << "dm=" << row << " t=" << column;
        }
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}

TEST(TestAsdInterpWithCoeff, NonZeroInputMatchesHostGolden)
{
    auto stream = OpTestInit(0);
    constexpr int64_t BATCH = 1;
    constexpr int64_t RS = 2;
    constexpr int64_t SUBCARRIER = 8;
    constexpr int64_t INTERP = 2;
    auto input = ComplexValues(BATCH * RS * SUBCARRIER);
    auto coefficients = ComplexValues(BATCH * INTERP * RS, 1);
    std::vector<std::complex<float>> output(BATCH * INTERP * SUBCARRIER);
    SipSt::Tensor x;
    SipSt::Tensor coeff;
    SipSt::Tensor out;
    ASSERT_EQ(x.Create(input, {BATCH, RS, SUBCARRIER}, ACL_COMPLEX64), 0);
    ASSERT_EQ(coeff.Create(coefficients, {BATCH, INTERP, RS}, ACL_COMPLEX64), 0);
    ASSERT_EQ(out.Create(output, {BATCH, INTERP, SUBCARRIER}, ACL_COMPLEX64), 0);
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
    for (int64_t interp = 0; interp < INTERP; ++interp) {
        for (int64_t subcarrier = 0; subcarrier < SUBCARRIER; ++subcarrier) {
            std::complex<double> expected{};
            for (int64_t rs = 0; rs < RS; ++rs) {
                expected += std::complex<double>(coefficients[interp * RS + rs]) *
                            std::complex<double>(input[rs * SUBCARRIER + subcarrier]);
            }
            ASSERT_LE(std::abs(std::complex<double>(output[interp * SUBCARRIER + subcarrier]) - expected), 2e-4);
        }
    }
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    TensorContext context;
    OpTestEnd(0, context, stream);
}
