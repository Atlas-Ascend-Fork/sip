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
#include <cmath>
#include <cstddef>
#include <vector>
// 旋转因子表生成器为 standalone 头文件（仅依赖标准库），按相对路径引入：
// 整数相位判定规格（cos 四分之一相位 / sin 半周期精确置 0）与逐表第一性重算一致
#include "../../../../../../ops/fft/c2c/fft_regbase/fft_regbase/large/fft_c2c_coefficients.h"

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// 与 TwiddleCos/TwiddleSin 相同的整数相位规格（独立重写，避免与被测实现互证）
float SpecCos(std::size_t phase, std::size_t period, double angle)
{
    return (4 * phase == period || 4 * phase == 3 * period) ? 0.0f : static_cast<float>(std::cos(angle));
}

float SpecSin(std::size_t phase, std::size_t period, double angle)
{
    return (2 * phase == period) ? 0.0f : static_cast<float>(std::sin(angle));
}
} // namespace

// FFT128 紧凑表：逐项与整数相位规格重算一致（含 inverse 两个符号方向）
TEST(TestC2CTwiddleTablePhase, CompactFft128MatchesPhaseSpec)
{
    for (bool inverse : {false, true}) {
        const std::vector<float> compact = fft::regbase_large::BuildCompactFft128Twiddles(inverse);
        const double sign = inverse ? 1.0 : -1.0;
        std::size_t complexOffset = 0;
        std::size_t exactSin = 0, exactCos = 0;
        for (std::size_t length = 2; length <= fft::regbase_large::kLocalFftSize; length <<= 1U) {
            const std::size_t half = length >> 1U;
            for (std::size_t j = 0; j < half; ++j) {
                const double angle = sign * 2.0 * kPi * static_cast<double>(j) / static_cast<double>(length);
                const std::size_t index = 2 * (complexOffset + j);
                EXPECT_FLOAT_EQ(compact[index], SpecCos(j, length, angle)) << "cos length=" << length << " j=" << j;
                EXPECT_FLOAT_EQ(compact[index + 1], SpecSin(j, length, angle)) << "sin length=" << length << " j=" << j;
                exactSin += (2 * j == length) ? 1 : 0;
                exactCos += (4 * j == length || 4 * j == 3 * length) ? 1 : 0;
            }
            complexOffset += half;
        }
        ASSERT_EQ(complexOffset, fft::regbase_large::kLocalFftSize - 1);
        // 紧凑表每阶段只存 j < half 的半表，半周期相位不落入存储项；
        // 四分之一相位（j=length/4、3*length/4）必须已被精确置零
        EXPECT_EQ(exactSin, std::size_t{0});
        EXPECT_GT(exactCos, std::size_t{0});
    }
}

// 物理布局 FFT128 表：与紧凑表逐项 bit 级一致（lane 位反转重排）
TEST(TestC2CTwiddleTablePhase, PhysicalFft128MatchesCompactLayout)
{
    for (bool inverse : {false, true}) {
        const std::vector<float> compact = fft::regbase_large::BuildCompactFft128Twiddles(inverse);
        const std::vector<float> physical = fft::regbase_large::BuildPhysicalFft128Twiddles(inverse);
        ASSERT_EQ(physical.size(), fft::regbase_large::kPhysicalTwiddleFloats);
        for (std::size_t stage = 0; stage < fft::regbase_large::kPhysicalTwiddleStageCount; ++stage) {
            const std::size_t half = std::size_t{2} << stage;
            const std::size_t stageBase = stage * fft::regbase_large::kPhysicalTwiddleStageFloats;
            for (std::size_t lane = 0; lane < fft::regbase_large::kVectorLanesFp32; ++lane) {
                const std::size_t j = fft::regbase_large::ReverseLowBits(lane, stage + 1);
                const std::size_t compactComplex = half - 1 + j;
                EXPECT_EQ(physical[stageBase + lane], compact[2 * compactComplex]);
                EXPECT_EQ(physical[stageBase + fft::regbase_large::kVectorLanesFp32 + lane],
                          compact[2 * compactComplex + 1]);
            }
        }
    }
}

// FFT256/512 物理表扩展段：四分之一相位 cos 与半周期相位 sin 按规格精确置零
TEST(TestC2CTwiddleTablePhase, PhysicalFft256And512ExtensionMatchesPhaseSpec)
{
    for (bool inverse : {false, true}) {
        const std::vector<float> table256 = fft::regbase_large::BuildPhysicalFft256Twiddles(inverse);
        const double sign = inverse ? 1.0 : -1.0;
        ASSERT_EQ(table256.size(), fft::regbase_large::kPhysicalTwiddleFloats + 256);
        std::size_t exactSin256 = 0;
        for (std::size_t halfChunk = 0; halfChunk < 2; ++halfChunk) {
            for (std::size_t lane = 0; lane < fft::regbase_large::kVectorLanesFp32; ++lane) {
                const std::size_t j = fft::regbase_large::ReverseLowBits(lane, 6) + 64 * halfChunk;
                const double angle = sign * 2.0 * kPi * static_cast<double>(j) / 256.0;
                const std::size_t base = fft::regbase_large::kPhysicalTwiddleFloats + 128 * halfChunk;
                EXPECT_FLOAT_EQ(table256[base + lane], SpecCos(j, 256, angle)) << "cos256 j=" << j;
                EXPECT_FLOAT_EQ(table256[base + 64 + lane], SpecSin(j, 256, angle)) << "sin256 j=" << j;
                exactSin256 += (2 * j == 256) ? 1 : 0;
            }
        }
        EXPECT_EQ(exactSin256, std::size_t{0});
        const std::vector<float> table512 = fft::regbase_large::BuildPhysicalFft512Twiddles(inverse);
        ASSERT_EQ(table512.size(), std::size_t{1536});
        for (std::size_t chunk = 0; chunk < 4; ++chunk) {
            for (std::size_t lane = 0; lane < fft::regbase_large::kVectorLanesFp32; ++lane) {
                const std::size_t j = fft::regbase_large::ReverseLowBits(lane, 6) + 64 * chunk;
                const double angle = sign * 2.0 * kPi * static_cast<double>(j) / 512.0;
                const std::size_t base = 1024 + 128 * chunk;
                EXPECT_FLOAT_EQ(table512[base + lane], SpecCos(j, 512, angle)) << "cos512 j=" << j;
                EXPECT_FLOAT_EQ(table512[base + 64 + lane], SpecSin(j, 512, angle)) << "sin512 j=" << j;
            }
        }
    }
}

// 非 Large 的生产表（radix-4 融合段、radix-2 尾段与 512 以下全表）：
// 逐项与整数相位规格重算一致，且 exact 相位计数与结构相符
TEST(TestC2CTwiddleTablePhase, BuildLocalTwiddlesMatchesPhaseSpec)
{
    for (bool inverse : {false, true}) {
        const double sign = inverse ? 1.0 : -1.0;
        for (int32_t n : {16, 32, 64, 128, 256, 512, 1024, 4096}) {
            fft::c2c::Descriptor d;
            d.n = n;
            d.inverse = inverse;
            const std::vector<float> table = fft::c2c::BuildLocalTwiddles(d);
            ASSERT_EQ(table.size(), static_cast<size_t>(2 * n)) << "n=" << n;
            if (n < 512) {
                std::size_t liveTwiddles = 0;
                std::size_t exactSin = 0, exactCos = 0;
                for (int32_t length = 2; length <= n; length <<= 1) {
                    const int32_t half = length >> 1;
                    for (int32_t j = 0; j < half; ++j) {
                        const double angle = sign * 2.0 * kPi * static_cast<double>(j) / static_cast<double>(length);
                        const size_t index = (liveTwiddles + static_cast<size_t>(j)) * 2;
                        EXPECT_FLOAT_EQ(table[index], SpecCos(j, length, angle)) << "cos n=" << n;
                        EXPECT_FLOAT_EQ(table[index + 1], SpecSin(j, length, angle)) << "sin n=" << n;
                        exactSin += (2 * j == length) ? 1 : 0;
                        exactCos += (4 * j == length || 4 * j == 3 * length) ? 1 : 0;
                    }
                    liveTwiddles += static_cast<size_t>(half);
                }
                ASSERT_EQ(liveTwiddles, static_cast<size_t>(n - 1)) << "n=" << n;
                EXPECT_EQ(exactSin, std::size_t{0});
                EXPECT_GT(exactCos, std::size_t{0});
                continue;
            }
            int32_t stages = 0;
            for (int32_t value = n; value > 1; value >>= 1) {
                ++stages;
            }
            std::size_t liveTwiddles = 0;
            int32_t quarter = 1;
            std::size_t exactSin = 0, exactCos = 0;
            for (int32_t pass = 0; pass < stages / 2; ++pass) {
                const size_t base = static_cast<size_t>(quarter - 1);
                const int32_t length = 4 * quarter;
                for (int32_t power = 1; power <= 3; ++power) {
                    for (int32_t j = 0; j < quarter; ++j) {
                        const double angle = sign * 2.0 * kPi * static_cast<double>(power * j) /
                                             static_cast<double>(length);
                        const size_t complexIndex = base + static_cast<size_t>((power - 1) * quarter + j);
                        const size_t index = complexIndex * 2;
                        EXPECT_FLOAT_EQ(table[index], SpecCos(power * j, length, angle)) << "cos n=" << n;
                        EXPECT_FLOAT_EQ(table[index + 1], SpecSin(power * j, length, angle)) << "sin n=" << n;
                        exactSin += (2 * power * j == length) ? 1 : 0;
                        exactCos += (4 * power * j == length || 4 * power * j == 3 * length) ? 1 : 0;
                    }
                }
                liveTwiddles += static_cast<size_t>(3 * quarter);
                quarter *= 4;
            }
            if ((stages & 1) != 0) {
                const int32_t half = n / 2;
                const size_t base = static_cast<size_t>(half - 1);
                for (int32_t j = 0; j < half; ++j) {
                    const double angle = sign * 2.0 * kPi * static_cast<double>(j) / static_cast<double>(n);
                    const size_t index = (base + static_cast<size_t>(j)) * 2;
                    EXPECT_FLOAT_EQ(table[index], SpecCos(j, n, angle)) << "tail cos n=" << n;
                    EXPECT_FLOAT_EQ(table[index + 1], SpecSin(j, n, angle)) << "tail sin n=" << n;
                    exactSin += (2 * j == n) ? 1 : 0;
                    exactCos += (4 * j == n || 4 * j == 3 * n) ? 1 : 0;
                }
                liveTwiddles += static_cast<size_t>(half);
            }
            ASSERT_EQ(liveTwiddles, static_cast<size_t>(n - 1)) << "n=" << n;
            EXPECT_GT(exactCos, std::size_t{0}) << "n=" << n;
        }
    }
}

// Large 路径路由：BuildLocalTwiddles 按 q 分派到对应物理表且逐项一致
TEST(TestC2CTwiddleTablePhase, BuildLocalTwiddlesLargeRoutesToPhysicalTables)
{
    for (bool inverse : {false, true}) {
        for (int32_t q : {128, 256, 512}) {
            fft::c2c::Descriptor d;
            d.n = 16384;
            d.q = q;
            d.inverse = inverse;
            const std::vector<float> routed = fft::c2c::BuildLocalTwiddles(d);
            const std::vector<float> direct = q == 128 ? fft::regbase_large::BuildPhysicalFft128Twiddles(inverse) :
                                              q == 256 ? fft::regbase_large::BuildPhysicalFft256Twiddles(inverse) :
                                                         fft::regbase_large::BuildPhysicalFft512Twiddles(inverse);
            ASSERT_EQ(routed.size(), direct.size()) << "q=" << q;
            EXPECT_EQ(routed, direct) << "q=" << q;
        }
    }
}
