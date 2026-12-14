/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "mki/kernel_info.h"
#include "mki/launch_param.h"
#include "mki/tensor.h"
#include "params/dedispersion.h"
#include "contrib/dedispersion/dedispersion/tiling/dedispersion_tiling.h"
#include "contrib/dedispersion/dedispersion/tiling/dedispersion_tiling_data.h"

namespace {
using namespace AsdSip;
constexpr auto SUCCESS = AsdSip::ErrorType::ACL_SUCCESS;

// 仅描述符即可: tiling 只读取形状/Numel, 不访问设备数据
Mki::Tensor MakeDescTensor(std::initializer_list<int64_t> dims)
{
    Mki::Tensor tensor;
    tensor.desc.dims = Mki::SVector<int64_t>(dims);
    tensor.desc.dtype = TENSOR_DTYPE_FLOAT;
    return tensor;
}

class TestDedispersionTilingBounds : public testing::Test {
protected:
    void SetUp() override { ASSERT_TRUE(kernelInfo_.AllocTilingHost(sizeof(DedispersionTilingData)).Ok()); }

    AspbStatus RunTiling(int64_t nF, int64_t nT, int64_t nDm)
    {
        Mki::LaunchParam param;
        param.SetParam(OpParam::Dedispersion{0.1f, 1.0f});
        param.AddInTensor(MakeDescTensor({nF, nT}));
        param.AddInTensor(MakeDescTensor({nF}));
        param.AddInTensor(MakeDescTensor({nDm}));
        return DedispersionTiling(param, kernelInfo_);
    }

    const DedispersionTilingData* Tiling() const
    {
        return reinterpret_cast<const DedispersionTilingData*>(kernelInfo_.GetTilingHostAddr());
    }

    Mki::KernelInfo kernelInfo_;
};

// 常规规模选组结果与修复前一致: actual >= ideal 恒成立且取整数, dp=1 即达 eff 上界, nDmPerBlk 恒为 1
TEST_F(TestDedispersionTilingBounds, NormalSizeSelectionUnchanged)
{
    for (int64_t nDm : {1, 2, 128, 1000, 4096}) {
        ASSERT_EQ(RunTiling(64, 4096, nDm), SUCCESS);
        EXPECT_EQ(Tiling()->nDmPerBlk, 1u);
        EXPECT_EQ(Tiling()->nDmTiles, static_cast<uint32_t>(nDm));
        EXPECT_GE(Tiling()->coreNum, 1u);
    }
}

// 超大 nDm(1e8/1e9): 枚举收紧为核数量级后 tiling 快速完成, 不再随 nDm 线性耗时(issue #783)
TEST_F(TestDedispersionTilingBounds, HugeDmEnumerationBounded)
{
    for (int64_t nDm : {static_cast<int64_t>(100000000), static_cast<int64_t>(1000000000)}) {
        ASSERT_EQ(RunTiling(64, 1, nDm), SUCCESS);
        EXPECT_EQ(Tiling()->nDmPerBlk, 1u);
        EXPECT_EQ(Tiling()->nDmTiles, static_cast<uint32_t>(nDm));
        EXPECT_GE(Tiling()->coreNum, 1u);
    }
}

// nDm 取张量层可描述的上限(INT32_MAX, 更大 dim 被 Mki::Tensor::Numel 拒绝): tiling 正常完成且
// nDmTiles 等字段不回绕。tiling 自身声明的输入域为 uint32 上界, 循环内 dTiles 以 uint64 计算
// 保证 (nDm + dp - 1) 在该域内不回绕(回绕将导致 waves 除零)
TEST_F(TestDedispersionTilingBounds, MaxDescribableDmTilingSane)
{
    ASSERT_EQ(RunTiling(1, 1, 2147483647LL), SUCCESS);
    EXPECT_EQ(Tiling()->nDmPerBlk, 1u);
    EXPECT_EQ(Tiling()->nDmTiles, 2147483647u);
    EXPECT_GE(Tiling()->coreNum, 1u);
}
} // namespace
