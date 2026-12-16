/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// rsDedispersion dm 非有限值行为用例（issue #794）：
// 宿主入口对 dm 仅校验 dtype/形状/stride，不校验数值域；kernel 以 dm 值计算偏移
// rawOff = 4.15e3*dm*(fref-f)(fref+f)/(f^2*fref^2)/timeReso/downTimeRate，
// dm 为 NaN/Inf 时 rawOff 非有限，越界守卫 `!(rawOff < outOfRange) || !(rawOff > -outOfRange)`
// 恒为真，该 DM 的全部频率通道被跳过，累加器保持初值 0，输出对应行全零，接口返回成功。
// 该行为已在 docs/zh/API_Reference/Domain/rsDedispersion.md 约束说明中如实声明，
// 本用例锁定"文档声明与实测输出一致"：NaN/Inf 行整行置零（脏值被覆写），
// dm=0 对照行 off 恒 0、输出等于各频率通道逐列求和。

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>
#include "test_common.h"
#include "mki/utils/status/status.h"
#include "mki/utils/log/log.h"
#include "test_util/float_util.h"
#include "test_util/util.cpp"
#include "domain/rs_api.h"
#include "acl/acl.h"

using namespace AsdSip;

namespace {

constexpr int64_t kNF = 4;
constexpr int64_t kNT = 16;
constexpr int64_t kNDm = 3;

struct DedispersionDmFixture {
    aclTensor* aclData = nullptr;
    aclTensor* aclFreq = nullptr;
    aclTensor* aclDm = nullptr;
    aclTensor* aclOut = nullptr;
    void* dataAddr = nullptr;
    void* freqAddr = nullptr;
    void* dmAddr = nullptr;
    void* outAddr = nullptr;
};

void FillDmFixtureInputs(std::vector<float>& data, std::vector<float>& freq, std::vector<float>& dm,
                         std::vector<float>& out)
{
    data.resize(kNF * kNT);
    for (int64_t i = 0; i < kNF; ++i) {
        for (int64_t t = 0; t < kNT; ++t) {
            data[i * kNT + t] = static_cast<float>(i * kNT + t + 1);
        }
    }
    freq = {1000.0f, 1250.0f, 1500.0f, 1750.0f};
    dm = {std::nanf("1"), std::numeric_limits<float>::infinity(), 0.0f};
    out.assign(kNDm * kNT, 999.0f);
}

void MakeDmFixture(DedispersionDmFixture& fx, const std::vector<float>& data, const std::vector<float>& freq,
                   const std::vector<float>& dm, const std::vector<float>& out)
{
    ASSERT_EQ(CreateAclTensor(data, {kNF, kNT}, &fx.dataAddr, aclDataType::ACL_FLOAT, &fx.aclData), 0);
    ASSERT_EQ(CreateAclTensor(freq, {kNF}, &fx.freqAddr, aclDataType::ACL_FLOAT, &fx.aclFreq), 0);
    ASSERT_EQ(CreateAclTensor(dm, {kNDm}, &fx.dmAddr, aclDataType::ACL_FLOAT, &fx.aclDm), 0);
    ASSERT_EQ(CreateAclTensor(out, {kNDm, kNT}, &fx.outAddr, aclDataType::ACL_FLOAT, &fx.aclOut), 0);
}

void DestroyDmFixture(DedispersionDmFixture& fx)
{
    if (fx.aclData != nullptr) {
        aclDestroyTensor(fx.aclData);
    }
    if (fx.aclFreq != nullptr) {
        aclDestroyTensor(fx.aclFreq);
    }
    if (fx.aclDm != nullptr) {
        aclDestroyTensor(fx.aclDm);
    }
    if (fx.aclOut != nullptr) {
        aclDestroyTensor(fx.aclOut);
    }
    if (fx.dataAddr != nullptr) {
        aclrtFree(fx.dataAddr);
    }
    if (fx.freqAddr != nullptr) {
        aclrtFree(fx.freqAddr);
    }
    if (fx.dmAddr != nullptr) {
        aclrtFree(fx.dmAddr);
    }
    if (fx.outAddr != nullptr) {
        aclrtFree(fx.outAddr);
    }
}

// NaN/Inf 行：约束说明声明的行为——全部频率通道被跳过，整行输出全零
void ExpectNonFiniteRowsAllZero(const std::vector<float>& outHost)
{
    for (int64_t t = 0; t < kNT; ++t) {
        EXPECT_EQ(outHost[0 * kNT + t], 0.0f) << "NaN dm row must be all-zero, t=" << t;
        EXPECT_EQ(outHost[1 * kNT + t], 0.0f) << "Inf dm row must be all-zero, t=" << t;
    }
}

// 对照行 dm=0：off 恒 0，输出 = 各频率通道逐列求和
void ExpectZeroDmRowEqualsColumnSum(const std::vector<float>& outHost, const std::vector<float>& data)
{
    for (int64_t t = 0; t < kNT; ++t) {
        float expect = 0.0f;
        for (int64_t i = 0; i < kNF; ++i) {
            expect += data[i * kNT + t];
        }
        EXPECT_FLOAT_EQ(outHost[2 * kNT + t], expect) << "zero-dm row must equal column sum, t=" << t;
    }
}

} // namespace

// dm = [NaN, +Inf, 0]：行 0/1 输出全零（且预置脏值 999 被覆写），行 2（dm=0）逐列求和
TEST(TestDedispersionDmNonFinite, NanAndInfDmRowsAreZeroedWhileZeroDmRowAccumulates)
{
    MkiRtStream stream = OpTestInit(0);

    std::vector<float> data;
    std::vector<float> freq;
    std::vector<float> dm;
    std::vector<float> out;
    FillDmFixtureInputs(data, freq, dm, out);

    DedispersionDmFixture fx;
    ASSERT_NO_FATAL_FAILURE(MakeDmFixture(fx, data, freq, dm, out));

    size_t workspaceSize = 1;
    ASSERT_EQ(rsDedispersionGetWorkspaceSize(workspaceSize), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(workspaceSize, size_t(0));

    ASSERT_EQ(rsDedispersion(fx.aclData, fx.aclFreq, fx.aclDm, fx.aclOut, 0.1f, 1.0f, stream, nullptr),
              AsdSip::ErrorType::ACL_SUCCESS);
    // 同步返回值纳入断言：同步失败时用例判失败，避免读到不完整/陈旧输出导致假绿或假红（issue #836）
    ASSERT_EQ(MkiRtStreamSynchronize(stream), 0);

    std::vector<float> outHost(kNDm * kNT, 0.0f);
    ASSERT_EQ(aclrtMemcpy(outHost.data(), outHost.size() * sizeof(float), fx.outAddr, outHost.size() * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ::ACL_SUCCESS);

    ExpectNonFiniteRowsAllZero(outHost);
    ExpectZeroDmRowEqualsColumnSum(outHost, data);

    DestroyDmFixture(fx);
    TensorContext context;
    OpTestEnd(0, context, stream);
}
