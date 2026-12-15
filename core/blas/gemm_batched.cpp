/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <limits>
#include "aclnn/opdev/common_types.h"
#include "aclnn/opdev/fp16_t.h"
#include "blas_common.h"
#include "blasplan/include/blasplan/BlasGemmBatchedPlan.h"
#include "hcgemm_batched.h"
#include "cgemm_batched.h"

using namespace AsdSip;
using namespace Mki;

constexpr int TWO = 2;
constexpr int THREE = 3;
constexpr int64_t PADNUM = 128;
// 文档约束：batchCount ∈ [1,26208]
constexpr int64_t GEMM_BATCHED_MAX_BATCH = 26208;

namespace AsdSip {

static int64_t GetTrans(const asdBlasOperation_t trans)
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

static AspbStatus checkDtype(const aclTensor* tensor, aclDataType dtype, const char* tensorName)
{
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(tensor, &dataType), "asdBlasGemmBatched: aclGetDataType");

    std::string errMsg{"blas asdBlasCgemm get wrong "};
    errMsg = errMsg + tensorName + " tensor dtype.";
    ASDSIP_ECHECK(dataType == dtype, errMsg, ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    return ErrorType::ACL_SUCCESS;
}

static AspbStatus ValidateBatchedGemmInputs(const int64_t m, const int64_t n, const int64_t k, const int64_t batchCount,
                                            const aclTensor* A, const aclTensor* B, const aclTensor* C,
                                            aclDataType dtype)
{
    ASDSIP_ECHECK(m > 0 && k > 0 && n > 0 && batchCount > 0,
                  "blas GemmBatched only supports m > 0 && k > 0 && n > 0 && batchCount > 0.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_ECHECK(m <= 32 && k <= 32 && n <= 32, "blas CgemmBatched only supports m <= 32 && k <= 32 && n <= 32.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK(A != nullptr && B != nullptr && C != nullptr, "blas GemmBatched requires non-null tensors.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    // 文档约束：batchCount ∈ [1,26208]，上界须先于元素数乘法校验
    ASDSIP_ECHECK(batchCount <= GEMM_BATCHED_MAX_BATCH, "blas GemmBatched only supports batchCount <= 26208.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    const int64_t maxMatElems = std::max({m * k, k * n, m * n});
    const int64_t elementBytes = dtype == aclDataType::ACL_COMPLEX32 ? sizeof(std::complex<op::fp16_t>) :
                                                                       sizeof(std::complex<float>);
    ASDSIP_ECHECK(batchCount <= std::numeric_limits<int64_t>::max() / elementBytes / maxMatElems,
                  "blas GemmBatched matrix storage size overflows int64.", ErrorType::ACL_ERROR_INVALID_PARAM);

    SIP_OP_CHECK_NUM_NOT_MATCH(A, batchCount * m * k, ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    SIP_OP_CHECK_NUM_NOT_MATCH(B, batchCount * k * n, ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    SIP_OP_CHECK_NUM_NOT_MATCH(C, batchCount * m * n, ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    AspbStatus status = checkDtype(A, dtype, "A");
    if (status != ErrorType::ACL_SUCCESS) {
        return status;
    }
    if ((status = checkDtype(B, dtype, "B")) != ErrorType::ACL_SUCCESS) {
        return status;
    }
    return checkDtype(C, dtype, "C");
}

AspbStatus asdBlasHCgemmBatched(asdBlasHandle handle, asdBlasOperation_t transa, asdBlasOperation_t transb,
                                const int64_t m, const int64_t n, const int64_t k,
                                const std::complex<op::fp16_t>& alpha, aclTensor* A, const int64_t lda, aclTensor* B,
                                const int64_t ldb, const std::complex<op::fp16_t>& beta, aclTensor* C,
                                const int64_t ldc, const int64_t batchCount)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas HCgemmBatched get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    AspbStatus status = ValidateBatchedGemmInputs(m, n, k, batchCount, A, B, C, aclDataType::ACL_COMPLEX32);
    if (status != ErrorType::ACL_SUCCESS) {
        return status;
    }

    int64_t gTransA = GetTrans(transa);
    ASDSIP_ECHECK(gTransA == 0, "blas HCgemmBatched only supports transa == 0.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    int64_t gTransB = GetTrans(transb);
    ASDSIP_ECHECK(gTransB == 0, "blas HCgemmBatched only supports transb == 0.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

    ASDSIP_ECHECK((alpha == std::complex<op::fp16_t>{1.0f, 0.0f}),
                  "blas HCgemmBatched only supports alpha == {1.0, 0.0}.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK((beta == std::complex<op::fp16_t>{0.0f, 0.0f}),
                  "blas HCgemmBatched only supports beta == {0.0, 0.0}.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

    ASDSIP_ECHECK(lda == k, "blas HCgemmBatched only supports lda == k.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK(ldb == n, "blas HCgemmBatched only supports ldb == n.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK(ldc == n, "blas HCgemmBatched only supports ldc == n.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

    try {
        AsdSip::BlasHCgemmBatchedPlan& plan = dynamic_cast<AsdSip::BlasHCgemmBatchedPlan&>(
            BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "HCgemmBatched plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        OpDesc opDesc;
        opDesc.opName = "HCgemmBatchedOperation";
        AsdSip::OpParam::HCgemmBatched param;

        param = {m, k, n, batchCount};
        opDesc.specificParam = param;
        SVector<aclTensor*> inTensors;
        inTensors.push_back(A);
        inTensors.push_back(B);
        inTensors.push_back(plan.gatherOffsets);
        SVector<aclTensor*> outTensors;
        outTensors.push_back(C);
        ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

        Status HCgemmBatchedStatus = RunAsdOpsV2(plan.GetStream(), opDesc, inTensors, outTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(HCgemmBatchedStatus.Ok(), HCgemmBatchedStatus.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasHCgemmBatched success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the op HCgemmBatched exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "HCgemmBatched Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasMakeHCgemmBatchedPlan(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas MakeHCgemmBatchedPlan failed.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    AsdSip::BlasHCgemmBatchedPlan* plan = nullptr;
    try {
        plan = new AsdSip::BlasHCgemmBatchedPlan();
        if (!BlasPlanCache::MakePlan(handle, plan)) {
            delete plan;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INVALID_PARAM)
                << "blas handle already bound to a plan, repeated initialization is not allowed.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make HCgemmBatched Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    // CreateTensor 内部含可抛出 bad_alloc/length_error 的 host 侧分配路径（mask tensor 构建）。
    // 此时 plan 已绑定 handle（MakePlan 返回 true），异常须就地捕获转换为错误码并 MarkFailed，
    // 避免异常穿透 AspbStatus C 接口边界导致宿主 std::terminate（issue #827）
    try {
        if (plan->CreateTensor() != ErrorType::ACL_SUCCESS) {
            plan->MarkFailed();
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR)
                << "Fail to create blas asdBlasMakeHCgemmBatchedPlan mask tensor.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
    } catch (const std::exception& e) {
        plan->MarkFailed();
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR)
            << "Fail to create blas asdBlasMakeHCgemmBatchedPlan mask tensor: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdBlasCgemmBatched(asdBlasHandle handle, asdBlasOperation_t transa, asdBlasOperation_t transb,
                               const int64_t m, const int64_t n, const int64_t k, const std::complex<float>& alpha,
                               aclTensor* A, const int64_t lda, aclTensor* B, const int64_t ldb,
                               const std::complex<float>& beta, aclTensor* C, const int64_t ldc,
                               const int64_t batchCount)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas CgemmBatched get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    AspbStatus status = ValidateBatchedGemmInputs(m, n, k, batchCount, A, B, C, aclDataType::ACL_COMPLEX64);
    if (status != ErrorType::ACL_SUCCESS) {
        return status;
    }

    int64_t gTransA = GetTrans(transa);
    ASDSIP_ECHECK(gTransA == 0, "blas CgemmBatched only supports transa == 0.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    int64_t gTransB = GetTrans(transb);
    ASDSIP_ECHECK(gTransB == 0, "blas CgemmBatched only supports transb == 0.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

    ASDSIP_ECHECK((alpha == std::complex<float>{1.0f, 0.0f}), "blas CgemmBatched only supports alpha == {1.0, 0.0}.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK((beta == std::complex<float>{0.0f, 0.0f}), "blas CgemmBatched only supports beta == {0.0, 0.0}.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    ASDSIP_ECHECK(lda == k, "blas CgemmBatched only supports lda == k.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK(ldb == n, "blas CgemmBatched only supports ldb == n.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK(ldc == n, "blas CgemmBatched only supports ldc == n.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

    try {
        AsdSip::BlasCgemmBatchedPlan& plan = dynamic_cast<AsdSip::BlasCgemmBatchedPlan&>(
            BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "CgemmBatched plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        OpDesc opDesc;
        opDesc.opName = "CgemmBatchedOperation";
        AsdSip::OpParam::CgemmBatched param;

        param = {m, k, n, batchCount};
        opDesc.specificParam = param;
        SVector<aclTensor*> inTensors;
        inTensors.push_back(A);
        inTensors.push_back(B);
        inTensors.push_back(plan.gatherOffsets);
        SVector<aclTensor*> outTensors;
        outTensors.push_back(C);
        ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

        Status CgemmBatchedStatus = RunAsdOpsV2(plan.GetStream(), opDesc, inTensors, outTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(CgemmBatchedStatus.Ok(), CgemmBatchedStatus.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasCgemmBatched success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the op CgemmBatched exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "CgemmBatched Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasMakeCgemmBatchedPlan(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas MakeCgemmBatchedPlan failed.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    AsdSip::BlasCgemmBatchedPlan* plan = nullptr;
    try {
        plan = new AsdSip::BlasCgemmBatchedPlan();
        if (!BlasPlanCache::MakePlan(handle, plan)) {
            delete plan;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INVALID_PARAM)
                << "blas handle already bound to a plan, repeated initialization is not allowed.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make CgemmBatched Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    // CreateTensor 内部含可抛出 bad_alloc/length_error 的 host 侧分配路径（mask tensor 构建）。
    // 此时 plan 已绑定 handle（MakePlan 返回 true），异常须就地捕获转换为错误码并 MarkFailed，
    // 避免异常穿透 AspbStatus C 接口边界导致宿主 std::terminate（issue #827）
    try {
        if (plan->CreateTensor() != ErrorType::ACL_SUCCESS) {
            plan->MarkFailed();
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR)
                << "Fail to create blas asdBlasMakeCgemmBatchedPlan mask tensor.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
    } catch (const std::exception& e) {
        plan->MarkFailed();
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR)
            << "Fail to create blas asdBlasMakeCgemmBatchedPlan mask tensor: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
