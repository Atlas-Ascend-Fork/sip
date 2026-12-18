/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// InterpByCoeffTiling 大 totalSubcarrier 整数溢出守卫用例（issue #859）：
// 描述符级张量直调 tiling（不访问设备数据，同 test_dedispersion_tiling_bounds.cpp 先例）：
// 1) 大 totalSubcarrier（1.2e8）× tailBatch ≠ 0 触发 ComputeTailBatchSplit else 分支
//    （修复前 totalSubcarrier * tailBatch 超 INT32_MAX 回绕，blockLength/blocksPerBatch 静默算错），
//    断言分块字段与修复前小输入口径连续、SetBlockDim/workspace 正确；
// 2) batchPerCore == 0 且 totalTailBlocks < 核数时 usedCubeCoreNum 取扩位后尾块数；
// 3) totalSubcarrier 超 INT32_MAX/2 上界（matSizeN = totalSubcarrier * 2 超 int32 表达域）显式拒绝；
// 4) 常规小输入与修复前逐位一致。

#include <gtest/gtest.h>
#include "mki/kernel_info.h"
#include "mki/launch_param.h"
#include "mki/tensor.h"
#include "params/interpbycoeff.h"
#include "blas/interpbycoeff/interpbycoeff/tiling/interpbycoeff_tiling.h"
#include "blas/interpbycoeff/interpbycoeff/tiling/interpbycoeff_tiling_data.h"

namespace {
using namespace AsdSip;
constexpr auto SUCCESS = AsdSip::ErrorType::ACL_SUCCESS;
constexpr auto INVALID_PARAM = AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM;
constexpr int32_t L0_SIZE = 65536;
constexpr int32_t DEFAULT_CUBE_NUM = 20;

// 仅描述符即可: tiling 只读取 inTensor(0).dtype 与 OpParam, 不访问设备数据
Mki::Tensor MakeDescTensor(std::initializer_list<int64_t> dims)
{
    Mki::Tensor tensor;
    tensor.desc.dims = Mki::SVector<int64_t>(dims);
    tensor.desc.dtype = TENSOR_DTYPE_COMPLEX64;
    return tensor;
}

class TestInterpByCoeffTilingOverflow : public testing::Test {
protected:
    // TCubeTiling 二进制段紧随 InterpByCoeffTilingData 之后写入, 预留充足余量
    void SetUp() override { ASSERT_TRUE(kernelInfo_.AllocTilingHost(sizeof(InterpByCoeffTilingData) + 65536).Ok()); }

    // x: [batch, rsNum, totalSubcarrier], coefficient: [batch, interpLength, rsNum],
    // output: [batch, interpLength, totalSubcarrier]
    AspbStatus RunTiling(int64_t batch, int64_t rsNum, int64_t totalSubcarrier, int64_t interpLength)
    {
        Mki::LaunchParam param;
        param.SetParam(OpParam::InterpByCoeff{static_cast<int32_t>(batch), static_cast<int32_t>(rsNum),
                                              static_cast<int32_t>(totalSubcarrier),
                                              static_cast<int32_t>(interpLength)});
        param.AddInTensor(MakeDescTensor({batch, rsNum, totalSubcarrier}));
        param.AddInTensor(MakeDescTensor({batch, interpLength, rsNum}));
        param.AddInTensor(MakeDescTensor({batch, interpLength, totalSubcarrier}));
        return InterpByCoeffTiling(param, kernelInfo_);
    }

    const InterpByCoeffTilingData* Tiling() const
    {
        return reinterpret_cast<const InterpByCoeffTilingData*>(kernelInfo_.GetTilingHostAddr());
    }

    Mki::KernelInfo kernelInfo_;
};

// 大 totalSubcarrier(1.2e8) x tailBatch=19(batch=19 < 核数): 修复前 1.2e8*19 超 INT32_MAX 回绕为负,
// blockLength 被钳为 1、blocksPerBatch 退化为 totalSubcarrier；修复后 64 位扩位计算正确。
// rsNum=2 时 maxBaseN = (65536/16/8)/(2*2)*16 = 2048, splitN = ceil(1.2e8/2048) = 58594,
// splitLength = ceil(120000000/58594/32)*32 = 2048
TEST_F(TestInterpByCoeffTilingOverflow, HugeSubcarrierTailBatch19)
{
    ASSERT_EQ(RunTiling(19, 2, 120000000, 2), SUCCESS);
    EXPECT_EQ(Tiling()->batchPerCore, 0);
    EXPECT_EQ(Tiling()->tailBatch, 19);
    EXPECT_EQ(Tiling()->splitN, 58594);
    EXPECT_EQ(Tiling()->splitLength, 2048);
    EXPECT_EQ(Tiling()->blockLength, 2048);
    EXPECT_EQ(Tiling()->blocksPerBatch, 58594);
    EXPECT_EQ(Tiling()->usedCubeCoreNum, DEFAULT_CUBE_NUM);
    EXPECT_EQ(kernelInfo_.GetBlockDim(), static_cast<uint32_t>(DEFAULT_CUBE_NUM));
    ASSERT_EQ(kernelInfo_.GetScratchSizes().size(), 1u);
    EXPECT_EQ(kernelInfo_.GetScratchSizes()[0], static_cast<uint64_t>(L0_SIZE) * DEFAULT_CUBE_NUM * 2);
}

// 大 totalSubcarrier x tailBatch=3(batch=23 >= 核数, batchPerCore != 0): usedCubeCoreNum 取满核数
TEST_F(TestInterpByCoeffTilingOverflow, HugeSubcarrierBatchPerCoreNonZero)
{
    ASSERT_EQ(RunTiling(23, 2, 120000000, 2), SUCCESS);
    EXPECT_EQ(Tiling()->batchPerCore, 1);
    EXPECT_EQ(Tiling()->tailBatch, 3);
    EXPECT_EQ(Tiling()->blockLength, 2048);
    EXPECT_EQ(Tiling()->blocksPerBatch, 58594);
    EXPECT_EQ(Tiling()->usedCubeCoreNum, DEFAULT_CUBE_NUM);
    EXPECT_EQ(kernelInfo_.GetBlockDim(), static_cast<uint32_t>(DEFAULT_CUBE_NUM));
}

// 小输入尾块分配: batch=3, ts=64, splitLength=64, else 分支 blockLength 收敛为 32,
// totalTailBlocks = 2*3 = 6 < 核数, usedCubeCoreNum 取 6（64 位扩位不改变小输入结果）
TEST_F(TestInterpByCoeffTilingOverflow, SmallInputTailBlocksAssignment)
{
    ASSERT_EQ(RunTiling(3, 2, 64, 2), SUCCESS);
    EXPECT_EQ(Tiling()->batchPerCore, 0);
    EXPECT_EQ(Tiling()->tailBatch, 3);
    EXPECT_EQ(Tiling()->splitN, 1);
    EXPECT_EQ(Tiling()->splitLength, 64);
    EXPECT_EQ(Tiling()->blockLength, 32);
    EXPECT_EQ(Tiling()->blocksPerBatch, 2);
    EXPECT_EQ(Tiling()->usedCubeCoreNum, 6);
    EXPECT_EQ(kernelInfo_.GetBlockDim(), 6u);
    ASSERT_EQ(kernelInfo_.GetScratchSizes().size(), 1u);
    EXPECT_EQ(kernelInfo_.GetScratchSizes()[0], static_cast<uint64_t>(L0_SIZE) * 6 * 2);
}

// totalSubcarrier 超 INT32_MAX/2 上界: matSizeN = totalSubcarrier * 2 超 int32 表达域, 显式拒绝
TEST_F(TestInterpByCoeffTilingOverflow, RejectSubcarrierOverUpperBound)
{
    EXPECT_EQ(RunTiling(3, 2, 1073741824LL, 2), INVALID_PARAM);
    EXPECT_EQ(RunTiling(3, 2, 2147483647LL, 2), INVALID_PARAM);
}
} // namespace
