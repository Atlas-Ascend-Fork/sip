/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <limits>

#include "cgemm.h"
#include "blas_common.h"
#include "blasplan/include/blasplan/BlasCgemmPlan.h"

using namespace AsdSip;
using namespace Mki;

constexpr int TWO = 2;
constexpr int THREE = 3;
constexpr int64_t PADNUM = 128;
// 文档约束：m,n,k ∈ [1,8192]
constexpr int64_t CGEMM_MAX_DIM = 8192;

namespace AsdSip {
int64_t GetTrans(const asdBlasOperation_t trans)
{
    int64_t gTrans = -1;
    if (trans == asdBlasOperation_t::ASDBLAS_OP_N) {
        gTrans = 0;
    } else if (trans == asdBlasOperation_t::ASDBLAS_OP_T) {
        gTrans = 1;
    } else if (trans == asdBlasOperation_t::ASDBLAS_OP_C) {
        gTrans = TWO;
    }
    return gTrans;
}

struct CgemmTensorParam {
    const aclTensor* A;
    const aclTensor* B;
    const aclTensor* C;
};

static AspbStatus CgemmParamCheck(asdBlasOperation_t transa, asdBlasOperation_t transb, int64_t m, int64_t n, int64_t k,
                                  int64_t lda, int64_t ldb, int64_t ldc)
{
    ASDSIP_ECHECK(GetTrans(transa) >= 0 && GetTrans(transb) >= 0, "Invalid Cgemm transpose mode.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    // 文档约束：m,n,k ∈ [1,8192]（docs/zh/API_Reference/BLAS/Cgemm.md），先于按维度的乘法/字节推算
    ASDSIP_ECHECK(m >= 1 && m <= CGEMM_MAX_DIM && n >= 1 && n <= CGEMM_MAX_DIM && k >= 1 && k <= CGEMM_MAX_DIM,
                  "blas asdBlasCgemm get m/n/k out of [1,8192].", ErrorType::ACL_ERROR_INVALID_PARAM);
    // The kernel reads the low uint32_t of each tiling dimension. Padding must fit too.
    constexpr int64_t maxDim = UINT32_MAX - (PADNUM - 1);
    ASDSIP_ECHECK(m > 0 && n > 0 && k > 0 && m <= maxDim && n <= maxDim && k <= maxDim,
                  "Cgemm dimensions exceed kernel range.", ErrorType::ACL_ERROR_INVALID_PARAM);
    const int64_t aRows = transa == asdBlasOperation_t::ASDBLAS_OP_N ? m : k;
    const int64_t bRows = transb == asdBlasOperation_t::ASDBLAS_OP_N ? k : n;
    const int64_t aCols = transa == asdBlasOperation_t::ASDBLAS_OP_N ? k : m;
    const int64_t bCols = transb == asdBlasOperation_t::ASDBLAS_OP_N ? n : k;
    ASDSIP_ECHECK(
        lda >= aRows && ldb >= bRows && ldc >= m && lda <= UINT32_MAX && ldb <= UINT32_MAX && ldc <= UINT32_MAX,
        "Expected lda >= " + std::to_string(aRows) + ", ldb >= " + std::to_string(bRows) +
            ", ldc >= " + std::to_string(m) + " within uint32 range. Got " + std::to_string(lda) + ", " +
            std::to_string(ldb) + ", " + std::to_string(ldc),
        ErrorType::ACL_ERROR_INVALID_PARAM);
    // 文档未约定 lda/ldb/ldc 上界；在 uint32 口径之上再按 int32 收紧
    ASDSIP_ECHECK(lda > 0 && lda <= INT32_MAX && ldb > 0 && ldb <= INT32_MAX && ldc > 0 && ldc <= INT32_MAX,
                  "blas asdBlasCgemm get invalid lda/ldb/ldc.", ErrorType::ACL_ERROR_INVALID_PARAM);
    constexpr int64_t maxElements = std::numeric_limits<int64_t>::max() / sizeof(std::complex<float>);
    const int64_t aPaddedRows = (aRows + PADNUM - 1) / PADNUM * PADNUM;
    const int64_t bPaddedRows = (bRows + PADNUM - 1) / PADNUM * PADNUM;
    const int64_t aPaddedCols = (aCols + PADNUM - 1) / PADNUM * PADNUM;
    const int64_t bPaddedCols = (bCols + PADNUM - 1) / PADNUM * PADNUM;
    ASDSIP_ECHECK(lda <= maxElements / aCols && ldb <= maxElements / bCols && ldc <= maxElements / n &&
                      aPaddedRows <= maxElements / aPaddedCols && bPaddedRows <= maxElements / bPaddedCols,
                  "Cgemm storage size exceeds address range.", ErrorType::ACL_ERROR_INVALID_PARAM);
    return ErrorType::ACL_SUCCESS;
}

AspbStatus CgemmDtypeCheck(struct CgemmTensorParam parm)
{
    auto ret = ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE;
    SIP_OP_CHECK_DTYPE_NOT_MATCH(parm.A, aclDataType::ACL_COMPLEX64, ret);
    SIP_OP_CHECK_DTYPE_NOT_MATCH(parm.B, aclDataType::ACL_COMPLEX64, ret);
    SIP_OP_CHECK_DTYPE_NOT_MATCH(parm.C, aclDataType::ACL_COMPLEX64, ret);
    return ErrorType::ACL_SUCCESS;
}

AspbStatus CgemmShapeCheck(struct CgemmTensorParam parm, const int64_t expectedA, const int64_t expectedB,
                           const int64_t expectedC)
{
    auto ret = ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    SIP_OP_CHECK_INVALID_SHAPE(parm.A, ret);
    SIP_OP_CHECK_INVALID_SHAPE(parm.B, ret);
    SIP_OP_CHECK_INVALID_SHAPE(parm.C, ret);
    // 元素数校验按转置与 leading dimension 折算实际存储元素数（master !140 口径），
    // 防止元素数不足的张量按声明形状进内核造成设备越界（issue #170）
    SIP_OP_CHECK_NUM_NOT_MATCH(parm.A, expectedA, ret);
    SIP_OP_CHECK_NUM_NOT_MATCH(parm.B, expectedB, ret);
    SIP_OP_CHECK_NUM_NOT_MATCH(parm.C, expectedC, ret);
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdBlasCgemm(asdBlasHandle handle, asdBlasOperation_t transa, asdBlasOperation_t transb, const int64_t m,
                        const int64_t n, const int64_t k, const std::complex<float>& alpha, aclTensor* A,
                        const int64_t lda, aclTensor* B, const int64_t ldb, const std::complex<float>& beta,
                        aclTensor* C, const int64_t ldc)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas Cgemm get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    struct CgemmTensorParam parm {
        A, B, C
    };
    auto ret = CgemmDtypeCheck(parm);
    ASDSIP_CHECK(ret == ErrorType::ACL_SUCCESS, "blas asdBlasCgemm dtype check failed.",
                 return ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    // 参数上界先于元素数乘法校验，避免 lda * aCols 等溢出
    ret = CgemmParamCheck(transa, transb, m, n, k, lda, ldb, ldc);
    ASDSIP_CHECK(ret == ErrorType::ACL_SUCCESS, "Cgemm parameter check failed.", return ret);
    int64_t aCols = (transa == asdBlasOperation_t::ASDBLAS_OP_N) ? k : m;
    int64_t bCols = (transb == asdBlasOperation_t::ASDBLAS_OP_N) ? n : k;
    ret = CgemmShapeCheck(parm, lda * aCols, ldb * bCols, ldc * n);
    ASDSIP_CHECK(ret == ErrorType::ACL_SUCCESS, "blas asdBlasCgemm shape check failed.",
                 return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);

    try {
        AsdSip::BlasCgemmPlan& plan = dynamic_cast<AsdSip::BlasCgemmPlan&>(BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "Cgemm plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        // 执行参数-plan 一致性校验：aug 缓冲按 plan 期形状分配（BlasCgemmPlan.cpp），
        // 执行 dims/转置与 plan 不一致时内核按 plan 缓冲 + 执行参数运算会设备越界
        // 读写（issue #170）
        const auto& planParam = plan.GetPlanParam();
        ASDSIP_ECHECK(
            transa == planParam.transa && transb == planParam.transb && m == planParam.m && n == planParam.n &&
                k == planParam.k && lda == planParam.lda && ldb == planParam.ldb && ldc == planParam.ldc,
            "Cgemm exec params do not match the plan created by MakeCgemmPlan.", ErrorType::ACL_ERROR_INVALID_PARAM);

        OpDesc opDesc;
        opDesc.opName = "CgemmOperation";
        AsdSip::OpParam::Cgemm param;

        int64_t gTransA = GetTrans(transa);
        int64_t gTransB = GetTrans(transb);
        int64_t ldaPad = (transa == asdBlasOperation_t::ASDBLAS_OP_N) ? ((m + PADNUM - 1) / PADNUM * PADNUM) :
                                                                        ((k + PADNUM - 1) / PADNUM * PADNUM);
        int64_t ldbPad = (transb == asdBlasOperation_t::ASDBLAS_OP_N) ? ((k + PADNUM - 1) / PADNUM * PADNUM) :
                                                                        ((n + PADNUM - 1) / PADNUM * PADNUM);
        param = {m, n, k, gTransA, gTransB, lda, ldb, ldc, ldaPad, ldbPad, alpha, beta};
        opDesc.specificParam = param;

        if (plan.augAAclTensors.size() != 2 || plan.augBAclTensors.size() != 2 || plan.augCAclTensors.size() != 4) {
            ASDSIP_LOG(ERROR) << "mask tensors error !";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
        SVector<aclTensor*> inTensors = {A, B};
        for (auto tensor : plan.augAAclTensors) {
            inTensors.push_back(tensor);
        }
        for (auto tensor : plan.augBAclTensors) {
            inTensors.push_back(tensor);
        }
        for (auto tensor : plan.augCAclTensors) {
            inTensors.push_back(tensor);
        }

        SVector<aclTensor*> outTensors = {C};
        ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

        Status cgemmStatus = RunAsdOpsV2(plan.GetStream(), opDesc, inTensors, outTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(cgemmStatus.Ok(), cgemmStatus.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasCgemm success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the op cgemm exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Cgemm Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasMakeCgemmPlan(asdBlasHandle handle, asdBlasOperation_t transa, asdBlasOperation_t transb, int64_t m,
                                int64_t n, int64_t k, int64_t lda, int64_t ldb, int64_t ldc)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas MakeCgemmPlan failed.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    auto ret = CgemmParamCheck(transa, transb, m, n, k, lda, ldb, ldc);
    ASDSIP_CHECK(ret == ErrorType::ACL_SUCCESS, "Cgemm plan parameter check failed.", return ret);

    // 异常安全（issue #171）：plan 由局部 unique_ptr 持有至 MakePlan 成功——
    // MakePlan 内部 unique_ptr 已接管 plan，catch 再 delete 构成 double-free；
    // handle 归调用方所有，不得在此删除；异常翻译为错误码返回，不逃逸
    // AspbStatus API（#131 约定对齐）
    std::unique_ptr<AsdSip::BlasCgemmPlan> planHolder;
    AsdSip::BlasCgemmPlan* plan = nullptr;
    try {
        planHolder.reset(new AsdSip::BlasCgemmPlan({transa, transb, m, n, k, lda, ldb, ldc}));
        if (!BlasPlanCache::MakePlan(handle, planHolder.get())) {
            // 重复绑定已由上方守卫拦截，此处防御性处理（issue #171）
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Cgemm Plan failed: insert to cache failed.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
        // MakePlan 成功：缓存已接管所有权，release 解除 planHolder 持有避免 double-free；
        // 失败路径 return 时 planHolder 析构自动释放（缓存未接管，无泄漏）
        plan = planHolder.release();
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Cgemm Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    // CreateTensor 内部含可抛出 bad_alloc/length_error 的 host 侧分配路径（mask tensor 构建）。
    // 此时 plan 已绑定 handle（MakePlan 返回 true），异常须就地捕获转换为错误码并 MarkFailed，
    // 避免异常穿透 AspbStatus C 接口边界导致宿主 std::terminate（issue #827）
    try {
        if (plan->CreateTensor() != ErrorType::ACL_SUCCESS) {
            plan->MarkFailed();
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Fail to create blas asdBlasMakeCgemmPlan mask tensor.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
    } catch (const std::exception& e) {
        plan->MarkFailed();
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR)
            << "Fail to create blas asdBlasMakeCgemmPlan mask tensor: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
