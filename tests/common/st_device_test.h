/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIP_ST_DEVICE_TEST_H
#define SIP_ST_DEVICE_TEST_H

#include <gtest/gtest.h>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>
#include "test_util/util.cpp"
#include "blas_api.h"

namespace SipSt {
using AsdSip::AspbStatus;
using AsdSip::ErrorType;
using MkiRtStream = aclrtStream;

struct Tensor {
    aclTensor* value = nullptr;
    void* address = nullptr;

    template <typename T>
    int Create(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype)
    {
        return CreateAclTensor(host, shape, &address, dtype, &value);
    }

    template <typename T>
    void Read(std::vector<T>& host) const
    {
        ASSERT_EQ(aclrtMemcpy(host.data(), host.size() * sizeof(T), address, host.size() * sizeof(T),
                              ACL_MEMCPY_DEVICE_TO_HOST),
                  ::ACL_SUCCESS);
    }

    ~Tensor()
    {
        if (value != nullptr) {
            aclDestroyTensor(value);
        }
        if (address != nullptr) {
            aclrtFree(address);
        }
    }
};

struct BlasCase {
    AsdSip::asdBlasHandle handle = nullptr;
    MkiRtStream stream = nullptr;

    BlasCase()
    {
        stream = OpTestInit(0);
        EXPECT_EQ(AsdSip::asdBlasCreate(handle), ErrorType::ACL_SUCCESS);
    }

    // BLAS plans must be created before a stream can be attached.
    void SetStream() const { ASSERT_EQ(AsdSip::asdBlasSetStream(handle, stream), ErrorType::ACL_SUCCESS); }

    void Sync() const { ASSERT_EQ(AsdSip::asdBlasSynchronize(handle), ErrorType::ACL_SUCCESS); }

    ~BlasCase()
    {
        if (handle != nullptr) {
            AsdSip::asdBlasDestroy(handle);
        }
        AsdSip::TensorContext context;
        OpTestEnd(0, context, stream);
    }
};

template <typename T, typename U>
void ExpectNear(const std::vector<T>& actual, const std::vector<U>& expected, double tolerance = 2e-4)
{
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_FALSE(actual.empty());
    for (size_t i = 0; i < actual.size(); ++i) {
        const std::complex<double> a(actual[i]);
        const std::complex<double> e(expected[i]);
        ASSERT_TRUE(std::isfinite(a.real()) && std::isfinite(a.imag())) << "index=" << i;
        ASSERT_LE(std::abs(a - e), tolerance * (1.0 + std::abs(e)))
            << "index=" << i << " actual=" << a << " expected=" << e;
    }
}

inline std::vector<std::complex<float>> ComplexValues(size_t count, int salt = 0)
{
    std::vector<std::complex<float>> values;
    values.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        values.emplace_back(static_cast<float>(static_cast<int>(i % 7) - 3 + salt) * 0.25f,
                            static_cast<float>(static_cast<int>(i % 5) - 2) * 0.5f);
    }
    return values;
}

inline std::vector<std::complex<float>> HalfToFloat(const std::vector<std::complex<op::fp16_t>>& input)
{
    std::vector<std::complex<float>> output;
    output.reserve(input.size());
    for (const auto& value : input) {
        output.emplace_back(static_cast<float>(value.real()), static_cast<float>(value.imag()));
    }
    return output;
}

inline std::vector<std::complex<op::fp16_t>> FloatToHalf(const std::vector<std::complex<float>>& input)
{
    std::vector<std::complex<op::fp16_t>> output;
    output.reserve(input.size());
    for (const auto& value : input) {
        output.emplace_back(op::fp16_t(value.real()), op::fp16_t(value.imag()));
    }
    return output;
}

} // namespace SipSt

#endif // SIP_ST_DEVICE_TEST_H
