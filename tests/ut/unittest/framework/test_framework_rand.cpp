/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// 测试框架随机张量工具自测（issue #876）：
// OpTestCreateHostRandTensor 的 LCG 种子由调用方按张量序号从 OP_TEST_RAND_SEED_BASE
// 派生，同一用例内多个随机输入张量携带的数据序列互不相同（此前每个张量都从同一
// 固定种子重启，多输入数据逐字节相同，掩盖共轭/交换类缺陷）；同一种子重复生成仍
// 位级一致——确定性不回退，issue #306 的跨编译器一致目标由工具链无关 LCG 保持。
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>

#include "test_common.h"
#include "mki/utils/status/status.h"
#include "mki/utils/log/log.h"
#include "test_util/util.cpp"
#include "ops.h"

using namespace AsdSip;
using namespace Mki;

namespace {

SVector<TensorDesc> SameDescs(size_t count, int64_t numel)
{
    SVector<TensorDesc> descs;
    for (size_t i = 0; i < count; i++) {
        descs.push_back({TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, {numel}});
    }
    return descs;
}

bool HostDataEqual(const Tensor& lhs, const Tensor& rhs)
{
    return lhs.dataSize == rhs.dataSize && std::memcmp(lhs.hostData, rhs.hostData, lhs.dataSize) == 0;
}

} // namespace

// 派生种子契约（纯 host，无设备依赖）：不同种子序列不同，同种子重复生成位级一致
TEST(TestOpTestRandTensor, DistinctSeedDistinctData)
{
    TensorDesc desc = {TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, {64}};
    Tensor seedA = OpTestCreateHostRandTensor(desc, OP_TEST_RAND_SEED_BASE);
    Tensor seedB = OpTestCreateHostRandTensor(desc, OP_TEST_RAND_SEED_BASE + 1U);
    Tensor seedARepeat = OpTestCreateHostRandTensor(desc, OP_TEST_RAND_SEED_BASE);

    EXPECT_FALSE(HostDataEqual(seedA, seedB)) << "distinct seeds must not repeat the same sequence";
    EXPECT_TRUE(HostDataEqual(seedA, seedARepeat)) << "same seed must regenerate identical data (determinism)";

    free(seedA.hostData);
    free(seedB.hostData);
    free(seedARepeat.hostData);
}

// 设备侧入口覆盖：OpTestMallocInTensors 按张量序号派生种子，同规格输入两两不同
TEST(TestOpTestRandTensor, MallocInTensorsInputsDistinct)
{
    int deviceId = 0;
    MkiRtStream stream = OpTestInit(deviceId);

    TensorContext context;
    OpTestMallocInTensors(SameDescs(3, 32), context);
    ASSERT_EQ(context.inTensors.size(), 3U);
    for (size_t i = 0; i + 1 < context.inTensors.size(); i++) {
        for (size_t j = i + 1; j < context.inTensors.size(); j++) {
            EXPECT_FALSE(HostDataEqual(context.inTensors[i], context.inTensors[j]))
                << "input tensors " << i << " and " << j << " must carry different data";
        }
    }

    OpTestEnd(deviceId, context, stream);
}

// aclTensorContext 入口同款覆盖
TEST(TestOpTestRandTensor, MallocInAclTensorsInputsDistinct)
{
    int deviceId = 0;
    MkiRtStream stream = OpTestInit(deviceId);

    aclTensorContext context;
    OpTestMallocInAclTensors(SameDescs(3, 32), context);
    ASSERT_EQ(context.inTensors.size(), 3U);
    for (size_t i = 0; i + 1 < context.inTensors.size(); i++) {
        for (size_t j = i + 1; j < context.inTensors.size(); j++) {
            EXPECT_FALSE(HostDataEqual(context.inTensors[i], context.inTensors[j]))
                << "input tensors " << i << " and " << j << " must carry different data";
        }
    }

    OpTestEnd(deviceId, context, stream);
}
