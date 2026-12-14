/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ops 层 DedispersionOperation InferShape 输出形状用例（issue #793）：
// 输出契约是 (nDm, nT)：第一维由 dm 张量（GetInTensor(2)）长度决定，第二维由 data 的 nT 决定。
// 修复前 InferShapeImpl 推导输出第一维误取 GetInTensor(1).Numel()（即 freq 的 nF），
// nDm != nF 时输出形状元数据错误（依赖 InferShape 结果分配输出缓冲的场景会越界/截断）。
// 本文件直调 operation->InferShape，断言输出 dims == (nDm, nT)，覆盖 nDm<nF 与 nDm>nF 两个方向。

#include <gtest/gtest.h>
#include <vector>
#include "test_common.h"
#include "mki/utils/status/status.h"
#include "mki/utils/log/log.h"
#include "test_util/float_util.h"
#include "test_util/util.cpp"
#include "ops.h"
#include "params/dedispersion.h"
#include "acl/acl.h"

using namespace AsdSip;
using namespace Mki;

namespace {

struct DedispersionInferShapeFixture {
    aclTensor* aclData = nullptr;
    aclTensor* aclFreq = nullptr;
    aclTensor* aclDm = nullptr;
    aclTensor* aclOut = nullptr;
    void* dataAddr = nullptr;
    void* freqAddr = nullptr;
    void* dmAddr = nullptr;
    void* outAddr = nullptr;

    void Make(int64_t nF, int64_t nT, int64_t nDm)
    {
        std::vector<float> data(nF * nT, 1.0f);
        std::vector<float> freq(nF, 1000.0f);
        std::vector<float> dm(nDm, 1.0f);
        std::vector<float> out(nDm * nT, 0.0f);
        ASSERT_EQ(CreateAclTensor(data, {nF, nT}, &dataAddr, aclDataType::ACL_FLOAT, &aclData), 0);
        ASSERT_EQ(CreateAclTensor(freq, {nF}, &freqAddr, aclDataType::ACL_FLOAT, &aclFreq), 0);
        ASSERT_EQ(CreateAclTensor(dm, {nDm}, &dmAddr, aclDataType::ACL_FLOAT, &aclDm), 0);
        ASSERT_EQ(CreateAclTensor(out, {nDm, nT}, &outAddr, aclDataType::ACL_FLOAT, &aclOut), 0);
    }

    void Destroy()
    {
        if (aclData != nullptr) {
            aclDestroyTensor(aclData);
        }
        if (aclFreq != nullptr) {
            aclDestroyTensor(aclFreq);
        }
        if (aclDm != nullptr) {
            aclDestroyTensor(aclDm);
        }
        if (aclOut != nullptr) {
            aclDestroyTensor(aclOut);
        }
        if (dataAddr != nullptr) {
            aclrtFree(dataAddr);
        }
        if (freqAddr != nullptr) {
            aclrtFree(freqAddr);
        }
        if (dmAddr != nullptr) {
            aclrtFree(dmAddr);
        }
        if (outAddr != nullptr) {
            aclrtFree(outAddr);
        }
    }
};

// 直调 operation->InferShape，断言输出 dims == (nDm, nT)
void RunInferShapeExpectDims(int64_t nF, int64_t nT, int64_t nDm)
{
    Mki::Operation* op = Ops::Instance().GetOperationByName("DedispersionOperation");
    ASSERT_NE(op, nullptr) << "operation not found: DedispersionOperation";

    DedispersionInferShapeFixture fx;
    fx.Make(nF, nT, nDm);

    LaunchParam launch;
    launch.SetParam(OpParam::Dedispersion{});
    launch.AddInTensor(fx.aclData);
    launch.AddInTensor(fx.aclFreq);
    launch.AddInTensor(fx.aclDm);
    launch.AddOutTensor(fx.aclOut);

    const Status status = op->InferShape(launch);
    ASSERT_TRUE(status.Ok()) << "InferShape should succeed for (nF=" << nF << ", nT=" << nT << ", nDm=" << nDm << ")";

    const SVector<int64_t>& dims = launch.GetOutTensor(0).desc.dims;
    ASSERT_EQ(dims.size(), 2u);
    EXPECT_EQ(dims[0], nDm) << "out dims[0] must be nDm (dm numel), not freq numel";
    EXPECT_EQ(dims[1], nT) << "out dims[1] must be nT (data dims[1])";

    fx.Destroy();
}

} // namespace

// nF=128, nDm=4, nT=1024：nDm < nF，修复前输出第一维被错误推导为 nF=128
TEST(TestDedispersionInferShape, OutputDimsFollowDmWhenDmSmallerThanFreq)
{
    MkiRtStream stream = OpTestInit(0);
    RunInferShapeExpectDims(128, 1024, 4);
    TensorContext context;
    OpTestEnd(0, context, stream);
}

// nF=4, nDm=16, nT=8：nDm > nF，修复前按错误形状分配输出缓冲会越界写
TEST(TestDedispersionInferShape, OutputDimsFollowDmWhenDmLargerThanFreq)
{
    MkiRtStream stream = OpTestInit(0);
    RunInferShapeExpectDims(4, 8, 16);
    TensorContext context;
    OpTestEnd(0, context, stream);
}
