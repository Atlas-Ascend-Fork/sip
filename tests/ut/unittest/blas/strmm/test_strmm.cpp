/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// asdBlasStrmm 负向校验用例（issue #133）：
// 输出张量 C 元素数不满足 m*n 时应被拦截，而非 kernel 越界写

#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include "test_common.h"
#include "mki/utils/status/status.h"
#include "mki/utils/log/log.h"
#include "test_util/float_util.h"
#include "test_util/util.cpp"
#include "blas_api.h"
#include "acl/acl.h"
#include "aclnn/acl_meta.h"

using namespace AsdSip;
using namespace Mki;

namespace {

// issue #133：C 元素数 < m*n 应返回 ACL_ERROR_OP_INPUT_NOT_MATCH
TEST(TestBlasStrmmNegative, OutputShapeValidation)
{
    int deviceId = 0;
    MkiRtStream stream = OpTestInit(deviceId);

    const int64_t m = 4;
    const int64_t n = 4;
    std::vector<float> aHost(m * m, 1.0f);
    std::vector<float> bHost(m * n, 1.0f);
    std::vector<float> cHost(m * n - 1, 0.0f); // 元素数 15 < m*n=16
    aclTensor* aclA = nullptr;
    aclTensor* aclB = nullptr;
    aclTensor* aclC = nullptr;
    void* aAddr = nullptr;
    void* bAddr = nullptr;
    void* cAddr = nullptr;
    ASSERT_EQ(CreateAclTensor(aHost, std::vector<int64_t>{m, m}, &aAddr, aclDataType::ACL_FLOAT, &aclA), 0);
    ASSERT_EQ(CreateAclTensor(bHost, std::vector<int64_t>{m, n}, &bAddr, aclDataType::ACL_FLOAT, &aclB), 0);
    ASSERT_EQ(CreateAclTensor(cHost, std::vector<int64_t>{m * n - 1}, &cAddr, aclDataType::ACL_FLOAT, &aclC), 0);

    asdBlasHandle handle;
    ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeStrmmPlan(handle), AsdSip::ErrorType::ACL_SUCCESS);

    EXPECT_EQ(asdBlasStrmm(handle, asdBlasSideMode_t::ASDBLAS_SIDE_LEFT, asdBlasFillMode_t::ASDBLAS_FILL_MODE_LOWER,
                           asdBlasOperation_t::ASDBLAS_OP_N, asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, m, n, 1.0f, aclA,
                           m, aclB, n, aclC, n),
              AsdSip::ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);

    asdBlasDestroy(handle);
    aclDestroyTensor(aclA);
    aclDestroyTensor(aclB);
    aclDestroyTensor(aclC);
    aclrtFree(aAddr);
    aclrtFree(bAddr);
    aclrtFree(cAddr);

    TensorContext context;
    OpTestEnd(deviceId, context, stream);
}

// issue #345：side/uplo/trans 超出枚举域应返回 ACL_ERROR_INVALID_PARAM，
// 不再经三目映射静默按 RIGHT/LOWER/转置计算
TEST(TestBlasStrmmNegative, RejectInvalidSideEnum)
{
    int deviceId = 0;
    MkiRtStream stream = OpTestInit(deviceId);

    const int64_t m = 4;
    const int64_t n = 4;
    std::vector<float> aHost(m * m, 1.0f);
    std::vector<float> bHost(m * n, 1.0f);
    std::vector<float> cHost(m * n, 0.0f);
    aclTensor* aclA = nullptr;
    aclTensor* aclB = nullptr;
    aclTensor* aclC = nullptr;
    void* aAddr = nullptr;
    void* bAddr = nullptr;
    void* cAddr = nullptr;
    ASSERT_EQ(CreateAclTensor(aHost, std::vector<int64_t>{m, m}, &aAddr, aclDataType::ACL_FLOAT, &aclA), 0);
    ASSERT_EQ(CreateAclTensor(bHost, std::vector<int64_t>{m, n}, &bAddr, aclDataType::ACL_FLOAT, &aclB), 0);
    ASSERT_EQ(CreateAclTensor(cHost, std::vector<int64_t>{m, n}, &cAddr, aclDataType::ACL_FLOAT, &aclC), 0);

    asdBlasHandle handle;
    ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeStrmmPlan(handle), AsdSip::ErrorType::ACL_SUCCESS);

    EXPECT_EQ(asdBlasStrmm(handle, static_cast<asdBlasSideMode_t>(42), asdBlasFillMode_t::ASDBLAS_FILL_MODE_LOWER,
                           asdBlasOperation_t::ASDBLAS_OP_N, asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, m, n, 1.0f, aclA,
                           m, aclB, n, aclC, n),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(asdBlasStrmm(handle, asdBlasSideMode_t::ASDBLAS_SIDE_LEFT, static_cast<asdBlasFillMode_t>(42),
                           asdBlasOperation_t::ASDBLAS_OP_N, asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, m, n, 1.0f, aclA,
                           m, aclB, n, aclC, n),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(asdBlasStrmm(handle, asdBlasSideMode_t::ASDBLAS_SIDE_LEFT, asdBlasFillMode_t::ASDBLAS_FILL_MODE_LOWER,
                           static_cast<asdBlasOperation_t>(42), asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, m, n, 1.0f,
                           aclA, m, aclB, n, aclC, n),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    asdBlasDestroy(handle);
    aclDestroyTensor(aclA);
    aclDestroyTensor(aclB);
    aclDestroyTensor(aclC);
    aclrtFree(aAddr);
    aclrtFree(bAddr);
    aclrtFree(cAddr);

    TensorContext context;
    OpTestEnd(deviceId, context, stream);
}

} // namespace

// asdBlasStrmm 三角语义正向校验（issue #721）与紧凑 leading dimension 负向校验（issue #724）：

namespace {

constexpr double kStrmmRelTol = 1e-5;

float StrmmValue(int64_t idx) { return 0.25f + static_cast<float>((idx * 7) % 21) / 16.0f; }

// host 双精度 golden：列主序紧凑 A/B/C；未引用三角按 BLAS STRMM 语义剔除后再参与乘累加
void StrmmGolden(bool sideLeft, bool uploUpper, bool transA, int64_t m, int64_t n, float alpha,
                 const std::vector<float>& aHost, const std::vector<float>& bHost, std::vector<float>& cGolden)
{
    int64_t triDim = sideLeft ? m : n;
    int64_t ldA = triDim;
    // opA 取三角后的矩阵（行主序紧凑：A[i][k] = aHost[i*ldA + k]，与内核 nd2nz 行主序
    // 步进读取一致），trans 再决定是否转置
    std::vector<double> triHost(static_cast<size_t>(ldA * triDim), 0.0);
    for (int64_t row = 0; row < triDim; row++) {
        for (int64_t col = 0; col < triDim; col++) {
            bool kept = uploUpper ? (row <= col) : (row >= col);
            if (kept) {
                triHost[static_cast<size_t>(row * ldA + col)] = static_cast<double>(
                    aHost[static_cast<size_t>(row * ldA + col)]);
            }
        }
    }
    cGolden.assign(static_cast<size_t>(m * n), 0.0f);
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            double sum = 0.0;
            if (sideLeft) {
                // C[i][j] = alpha * sum_k op(A)[i][k] * B[k][j]，k ∈ [0, m)
                for (int64_t k = 0; k < m; k++) {
                    double av = transA ? triHost[static_cast<size_t>(k * ldA + i)] :
                                         triHost[static_cast<size_t>(i * ldA + k)];
                    double bv = static_cast<double>(bHost[static_cast<size_t>(k * n + j)]);
                    sum += av * bv;
                }
            } else {
                // C[i][j] = alpha * sum_k B[i][k] * op(A)[k][j]，k ∈ [0, n)
                for (int64_t k = 0; k < n; k++) {
                    double bv = static_cast<double>(bHost[static_cast<size_t>(i * n + k)]);
                    double av = transA ? triHost[static_cast<size_t>(j * ldA + k)] :
                                         triHost[static_cast<size_t>(k * ldA + j)];
                    sum += bv * av;
                }
            }
            cGolden[static_cast<size_t>(i * n + j)] = static_cast<float>(alpha * sum);
        }
    }
}

void RunStrmmPositiveCase(bool sideLeft, bool uploUpper, bool transA, int64_t m, int64_t n)
{
    // strmm 三角掩码 scratch 经 AIV->AIC 跨核传递, 对显存页隔离敏感: 设备保持模式下
    // 前序用例释放的脏页可能被本用例 workspace/输出复用, m>128 跨 tile 用例读到未初始
    // 化数据输出 nan (CI 实测 269 例中偶发 1 例)。开始前强制基线双重复位 (Mki+ACL,
    // OpTestResetBeforeCase), 本用例内分配均来自全新显存池; 结束时 OpTestMarkResetOnEnd
    // 同样复位, 保护紧随其后的下一个用例。与 dot 族同口径, 代价 6 例约 20s。
    OpTestResetBeforeCase(0);
    MkiRtStream stream = OpTestInit(0);

    asdBlasSideMode_t side = sideLeft ? asdBlasSideMode_t::ASDBLAS_SIDE_LEFT : asdBlasSideMode_t::ASDBLAS_SIDE_RIGHT;
    asdBlasFillMode_t uplo = uploUpper ? asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER :
                                         asdBlasFillMode_t::ASDBLAS_FILL_MODE_LOWER;
    asdBlasOperation_t trans = transA ? asdBlasOperation_t::ASDBLAS_OP_T : asdBlasOperation_t::ASDBLAS_OP_N;
    int64_t triDim = sideLeft ? m : n;

    // A 全部元素赋非零值（含未引用三角），落在 issue #721 描述的触发域
    std::vector<float> aHost(static_cast<size_t>(triDim * triDim));
    for (size_t idx = 0; idx < aHost.size(); idx++) {
        aHost[idx] = StrmmValue(static_cast<int64_t>(idx) + 1);
    }
    std::vector<float> bHost(static_cast<size_t>(m * n));
    for (size_t idx = 0; idx < bHost.size(); idx++) {
        bHost[idx] = StrmmValue(static_cast<int64_t>(idx) * 3 + 2);
    }
    const float alpha = 2.0f;
    std::vector<float> cHost(static_cast<size_t>(m * n), 0.0f);

    aclTensor* aclA = nullptr;
    aclTensor* aclB = nullptr;
    aclTensor* aclC = nullptr;
    void* aAddr = nullptr;
    void* bAddr = nullptr;
    void* cAddr = nullptr;
    ASSERT_EQ(CreateAclTensor(aHost, std::vector<int64_t>{triDim, triDim}, &aAddr, aclDataType::ACL_FLOAT, &aclA), 0);
    ASSERT_EQ(CreateAclTensor(bHost, std::vector<int64_t>{m, n}, &bAddr, aclDataType::ACL_FLOAT, &aclB), 0);
    ASSERT_EQ(CreateAclTensor(cHost, std::vector<int64_t>{m, n}, &cAddr, aclDataType::ACL_FLOAT, &aclC), 0);

    asdBlasHandle handle;
    ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeStrmmPlan(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasSetStream(handle, static_cast<aclrtStream>(stream)), AsdSip::ErrorType::ACL_SUCCESS);

    ASSERT_EQ(asdBlasStrmm(handle, side, uplo, trans, asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, m, n, alpha, aclA,
                           triDim, aclB, m, aclC, m),
              AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasSynchronize(handle), AsdSip::ErrorType::ACL_SUCCESS);
    asdBlasDestroy(handle);

    std::vector<float> cOut(static_cast<size_t>(m * n), 0.0f);
    ASSERT_EQ(aclrtMemcpy(cOut.data(), cOut.size() * sizeof(float), cAddr, cOut.size() * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST),
              ::ACL_SUCCESS);

    std::vector<float> cGolden;
    StrmmGolden(sideLeft, uploUpper, transA, m, n, alpha, aHost, bHost, cGolden);
    for (int64_t row = 0; row < m; row++) {
        for (int64_t col = 0; col < n; col++) {
            size_t idx = static_cast<size_t>(row * n + col);
            double actual = static_cast<double>(cOut[idx]);
            double golden = static_cast<double>(cGolden[idx]);
            double rel = std::fabs(actual - golden) / (std::fabs(golden) + 1e-10);
            ASSERT_LT(rel, kStrmmRelTol) << "side=" << sideLeft << " uploUpper=" << uploUpper << " transA=" << transA
                                         << " m=" << m << " n=" << n << " C[" << row << "][" << col << "]";
        }
    }

    aclDestroyTensor(aclA);
    aclDestroyTensor(aclB);
    aclDestroyTensor(aclC);
    aclrtFree(aAddr);
    aclrtFree(bAddr);
    aclrtFree(cAddr);

    // strmm 三角掩码经框架 scratch workspace 做 AIV→AIC 跨核传递(掩码矩阵随 m/n 变化,
    // RunAsdOpsV2 按 tiling scratch 精确分配), 设备保持模式下该 workspace 与输出 tensor
    // 偶发复用前序用例释放的脏页, m>128 跨 tile 边界用例读到未初始化数据使 C 出现 nan
    // (CI 269 例仅 TriUpperLeftMultiTileM130 失败, 与 dot 族 CI run#396 的 workspace
    // 脏页 nan 同源)。按 dot 族同口径回退基线复位恢复显存页隔离,
    // 代价 6 例约 20s (见 test_util/util.cpp OpTestMarkResetOnEnd)。
    OpTestMarkResetOnEnd();
    TensorContext context;
    OpTestEnd(0, context, stream);
}

} // namespace

// side=LEFT 且 uplo=UPPER：下三角非零数据不得污染结果
TEST(TestBlasStrmmPositive, TriUpperLeftPollutedLowerTriangle) { RunStrmmPositiveCase(true, true, false, 4, 4); }

// side=LEFT 且 uplo=LOWER：上三角非零数据不得污染结果
TEST(TestBlasStrmmPositive, TriLowerLeftPollutedUpperTriangle) { RunStrmmPositiveCase(true, false, false, 4, 4); }

// side=RIGHT 且 uplo=UPPER：下三角非零数据不得污染结果
TEST(TestBlasStrmmPositive, TriUpperRightPollutedLowerTriangle) { RunStrmmPositiveCase(false, true, false, 4, 4); }

// side=RIGHT 且 uplo=LOWER：上三角非零数据不得污染结果
TEST(TestBlasStrmmPositive, TriLowerRightPollutedUpperTriangle) { RunStrmmPositiveCase(false, false, false, 4, 4); }

// m>128 跨 128 分块边界的对角块掩码（掩码在元素级生效，跨块不丢段）
TEST(TestBlasStrmmPositive, TriUpperLeftMultiTileM130) { RunStrmmPositiveCase(true, true, false, 130, 130); }

// trans=OP_T 时掩码仍作用于 A 原始布局，转置后三角方向翻转不引入污染
TEST(TestBlasStrmmPositive, TriUpperLeftTransTM130) { RunStrmmPositiveCase(true, true, true, 130, 130); }

// issue #724：非紧凑 leading dimension 显式拒绝（side=LEFT 要求 lda==m、ldb==m、ldc==m）
TEST(TestBlasStrmmNegative, RejectLdaMismatchSideLeft)
{
    int deviceId = 0;
    MkiRtStream stream = OpTestInit(deviceId);

    const int64_t m = 4;
    const int64_t n = 4;
    std::vector<float> aHost(m * m, 1.0f);
    std::vector<float> bHost(m * n, 1.0f);
    std::vector<float> cHost(m * n, 0.0f);
    aclTensor* aclA = nullptr;
    aclTensor* aclB = nullptr;
    aclTensor* aclC = nullptr;
    void* aAddr = nullptr;
    void* bAddr = nullptr;
    void* cAddr = nullptr;
    ASSERT_EQ(CreateAclTensor(aHost, std::vector<int64_t>{m, m}, &aAddr, aclDataType::ACL_FLOAT, &aclA), 0);
    ASSERT_EQ(CreateAclTensor(bHost, std::vector<int64_t>{m, n}, &bAddr, aclDataType::ACL_FLOAT, &aclB), 0);
    ASSERT_EQ(CreateAclTensor(cHost, std::vector<int64_t>{m, n}, &cAddr, aclDataType::ACL_FLOAT, &aclC), 0);

    asdBlasHandle handle;
    ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeStrmmPlan(handle), AsdSip::ErrorType::ACL_SUCCESS);

    EXPECT_EQ(asdBlasStrmm(handle, asdBlasSideMode_t::ASDBLAS_SIDE_LEFT, asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                           asdBlasOperation_t::ASDBLAS_OP_N, asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, m, n, 1.0f, aclA,
                           m + 1, aclB, m, aclC, m),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(asdBlasStrmm(handle, asdBlasSideMode_t::ASDBLAS_SIDE_LEFT, asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                           asdBlasOperation_t::ASDBLAS_OP_N, asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, m, n, 1.0f, aclA,
                           m, aclB, m + 1, aclC, m),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    EXPECT_EQ(asdBlasStrmm(handle, asdBlasSideMode_t::ASDBLAS_SIDE_LEFT, asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                           asdBlasOperation_t::ASDBLAS_OP_N, asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, m, n, 1.0f, aclA,
                           m, aclB, m, aclC, m + 1),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    asdBlasDestroy(handle);
    aclDestroyTensor(aclA);
    aclDestroyTensor(aclB);
    aclDestroyTensor(aclC);
    aclrtFree(aAddr);
    aclrtFree(bAddr);
    aclrtFree(cAddr);

    TensorContext context;
    OpTestEnd(deviceId, context, stream);
}

// issue #724：side=RIGHT 要求 lda==n
TEST(TestBlasStrmmNegative, RejectLdaMismatchSideRight)
{
    int deviceId = 0;
    MkiRtStream stream = OpTestInit(deviceId);

    const int64_t m = 4;
    const int64_t n = 4;
    std::vector<float> aHost(n * n, 1.0f);
    std::vector<float> bHost(m * n, 1.0f);
    std::vector<float> cHost(m * n, 0.0f);
    aclTensor* aclA = nullptr;
    aclTensor* aclB = nullptr;
    aclTensor* aclC = nullptr;
    void* aAddr = nullptr;
    void* bAddr = nullptr;
    void* cAddr = nullptr;
    ASSERT_EQ(CreateAclTensor(aHost, std::vector<int64_t>{n, n}, &aAddr, aclDataType::ACL_FLOAT, &aclA), 0);
    ASSERT_EQ(CreateAclTensor(bHost, std::vector<int64_t>{m, n}, &bAddr, aclDataType::ACL_FLOAT, &aclB), 0);
    ASSERT_EQ(CreateAclTensor(cHost, std::vector<int64_t>{m, n}, &cAddr, aclDataType::ACL_FLOAT, &aclC), 0);

    asdBlasHandle handle;
    ASSERT_EQ(asdBlasCreate(handle), AsdSip::ErrorType::ACL_SUCCESS);
    ASSERT_EQ(asdBlasMakeStrmmPlan(handle), AsdSip::ErrorType::ACL_SUCCESS);

    EXPECT_EQ(asdBlasStrmm(handle, asdBlasSideMode_t::ASDBLAS_SIDE_RIGHT, asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER,
                           asdBlasOperation_t::ASDBLAS_OP_N, asdBlasDiagType_t::ASDBLAS_DIAG_NON_UNIT, m, n, 1.0f, aclA,
                           n + 1, aclB, m, aclC, m),
              AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    asdBlasDestroy(handle);
    aclDestroyTensor(aclA);
    aclDestroyTensor(aclB);
    aclDestroyTensor(aclC);
    aclrtFree(aAddr);
    aclrtFree(bAddr);
    aclrtFree(cAddr);

    TensorContext context;
    OpTestEnd(deviceId, context, stream);
}
