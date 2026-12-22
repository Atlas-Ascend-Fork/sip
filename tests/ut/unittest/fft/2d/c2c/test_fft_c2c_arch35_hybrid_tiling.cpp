/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// FftC2CArch35HybridTiling 入参守卫负向用例（issue #860）：radixListLen 下界、UB 瓦片预算与 rows
// 整除性校验。守卫本体抽为 FftC2CArch35HybridParamCheck（不依赖平台，先于除法执行），负向断言经其
// 直测可在任意平台执行；tiling 入口本身受 ASCEND_950 门控（950 上直调走全链路，非 950 平台恒成功），
// 与 test_fft_c2c_2d.cpp 的 #352 平台分支口径一致。本文件随 fft/2d/c2c 目录 aux_source_directory
// 自动注册（hybrid pass 为 2D 规划器的 arch35 混合基 pass）。

#include <gtest/gtest.h>
#include "mki/kernel_info.h"
#include "mki/launch_param.h"
#include "mki/utils/platform/platform_info.h"
#include "params/fft_c2c_arch35.h"
#include "fft/c2c/arch35/fft_c2c_arch35/tiling/fft_c2c_arch35_gemm_tiling.h"

namespace {
using namespace AsdSip;
constexpr auto SUCCESS = AsdSip::ErrorType::ACL_SUCCESS;
constexpr auto INVALID_PARAM = AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM;

// 规划器同形 Hybrid 入参（fft_c2c2d_arch35.cpp launchHybridPass 约定）：
// fftN=2D fftM（短维 L）、batchSize=batch*fftN（恒整除）、radixListLen=2D fftN（瓦片行数）
Mki::LaunchParam MakeHybridParam(int64_t fftM, int64_t batchSize, int64_t radixListLen)
{
    Mki::LaunchParam param;
    param.SetParam(OpParam::FftC2CArch35{fftM, batchSize, radixListLen, 0, false, false, false, true});
    return param;
}

// 直测守卫本体：返回校验结果并经出参回填派生维度
AspbStatus RunParamCheck(int64_t fftM, int64_t batchSize, int64_t radixListLen, int64_t& fftMLocal, int64_t& fftNLocal,
                         int64_t& nDimLocal)
{
    OpParam::FftC2CArch35 opParam = {fftM, batchSize, radixListLen, 0, false, false, false, true};
    return FftC2CArch35HybridParamCheck(opParam, fftMLocal, fftNLocal, nDimLocal);
}
} // namespace

// 规划器同形合法入参（2D 500×50，batch=2）：守卫通过，派生维度回填正确
TEST(TestFftC2CArch35HybridTilingGuard, PlannerShapedParamAccepted)
{
    int64_t fftMLocal = 0;
    int64_t fftNLocal = 0;
    int64_t nDimLocal = 0;
    EXPECT_EQ(RunParamCheck(50, 1000, 500, fftMLocal, fftNLocal, nDimLocal), SUCCESS);
    EXPECT_EQ(fftMLocal, 50);
    EXPECT_EQ(fftNLocal, 500);
    EXPECT_EQ(nDimLocal, 104); // RoundUp8(2*50)
}

// radixListLen = 0：下界校验拒绝，不再执行除法（修复前该输入在入口处 host 整数除零）
TEST(TestFftC2CArch35HybridTilingGuard, RadixListLenZeroRejected)
{
    int64_t fftMLocal = 0;
    int64_t fftNLocal = 0;
    int64_t nDimLocal = 0;
    EXPECT_EQ(RunParamCheck(50, 1000, 0, fftMLocal, fftNLocal, nDimLocal), INVALID_PARAM);
}

// radixListLen < 0：下界校验拒绝（修复前负值商无意义且 tiling 字段回绕）
TEST(TestFftC2CArch35HybridTilingGuard, RadixListLenNegativeRejected)
{
    int64_t fftMLocal = 0;
    int64_t fftNLocal = 0;
    int64_t nDimLocal = 0;
    EXPECT_EQ(RunParamCheck(50, 1000, -2, fftMLocal, fftNLocal, nDimLocal), INVALID_PARAM);
}

// batchSize 不能被 radixListLen 整除：整除性校验拒绝（修复前余数行被 floor 静默截断，设备矩阵数失配）
TEST(TestFftC2CArch35HybridTilingGuard, BatchSizeNotDivisibleRejected)
{
    int64_t fftMLocal = 0;
    int64_t fftNLocal = 0;
    int64_t nDimLocal = 0;
    EXPECT_EQ(RunParamCheck(50, 1001, 500, fftMLocal, fftNLocal, nDimLocal), INVALID_PARAM);
}

// UB 瓦片预算上界：fftM=8 → nDim=16，radixListLen=3392 时 3392*16*4+4160 > 216KB，守卫拒绝
TEST(TestFftC2CArch35HybridTilingGuard, UbTileBudgetExceededRejected)
{
    int64_t fftMLocal = 0;
    int64_t fftNLocal = 0;
    int64_t nDimLocal = 0;
    EXPECT_EQ(RunParamCheck(8, 3392, 3392, fftMLocal, fftNLocal, nDimLocal), INVALID_PARAM);
}

// UB 瓦片预算边界内：radixListLen=3391 恰好 3391*16*4+4160 == 216KB，守卫放行（预算校验前移不改变上界）
TEST(TestFftC2CArch35HybridTilingGuard, UbTileBudgetBoundaryAccepted)
{
    int64_t fftMLocal = 0;
    int64_t fftNLocal = 0;
    int64_t nDimLocal = 0;
    EXPECT_EQ(RunParamCheck(8, 3391, 3391, fftMLocal, fftNLocal, nDimLocal), SUCCESS);
    EXPECT_EQ(fftNLocal, 3391);
    EXPECT_EQ(nDimLocal, 16);
}

// fftM（短维 L）下界（issue #882）：fftM ∈ {-3,-1,0} 时 nDim 退化为 0，UB 预算表达式退化为常量恒通过，
// 无效 tiling（fftM<=0/nDim=0）原会以 maxCore 下发；修复后下界校验在预算校验前拦截
TEST(TestFftC2CArch35HybridTilingGuard, FftMNonPositiveRejected)
{
    int64_t fftMLocal = 0;
    int64_t fftNLocal = 0;
    int64_t nDimLocal = 0;
    EXPECT_EQ(RunParamCheck(0, 1000, 500, fftMLocal, fftNLocal, nDimLocal), INVALID_PARAM);
    EXPECT_EQ(RunParamCheck(-1, 1000, 500, fftMLocal, fftNLocal, nDimLocal), INVALID_PARAM);
    EXPECT_EQ(RunParamCheck(-3, 1000, 500, fftMLocal, fftNLocal, nDimLocal), INVALID_PARAM);
}

// batchSize 符号下界（issue #882）：负 batch 恰被 radixListLen 整除时原会通过整除校验并以负 rows 下发；
// 修复后符号校验在整除校验前拦截
TEST(TestFftC2CArch35HybridTilingGuard, BatchSizeNegativeRejected)
{
    int64_t fftMLocal = 0;
    int64_t fftNLocal = 0;
    int64_t nDimLocal = 0;
    EXPECT_EQ(RunParamCheck(50, -1000, 500, fftMLocal, fftNLocal, nDimLocal), INVALID_PARAM);
}

// tiling 入口直调：950 上走全链路（batch 按整除语义落位、派生字段正确）；非 950 平台入口不生效（门控），
// 直调恒成功（回归保护，口径同 test_fft_c2c_2d.cpp #352 平台分支）
TEST(TestFftC2CArch35HybridTilingGuard, EntryTilingGateBehavior)
{
    Mki::KernelInfo kernelInfo;
    ASSERT_TRUE(kernelInfo.AllocTilingHost(sizeof(FftHybridTilingData)).Ok());
    Mki::LaunchParam param = MakeHybridParam(50, 1000, 500);
    AspbStatus status = FftC2CArch35HybridTiling(param, kernelInfo);
    if (Mki::PlatformInfo::Instance().GetPlatformType() == Mki::PlatformType::ASCEND_950) {
        EXPECT_EQ(status, SUCCESS);
        const auto* tiling = reinterpret_cast<const FftHybridTilingData*>(kernelInfo.GetTilingHostAddr());
        EXPECT_EQ(tiling->batch, 2); // 1000 / 500
        EXPECT_EQ(tiling->fftN, 500);
        EXPECT_EQ(tiling->fftM, 50);
        EXPECT_EQ(tiling->nDim, 104);
    } else {
        EXPECT_EQ(status, SUCCESS);
    }
}
