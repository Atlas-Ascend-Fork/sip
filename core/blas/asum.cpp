/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asum.h"
#include "blas_common.h"
#include "blasplan/include/blasplan/BlasAsumPlan.h"

using namespace AsdSip;
using namespace Mki;

constexpr int32_t ELEMENTS_EACH_COMPLEX64 = 2;
constexpr uint32_t RESULT_SIZE = 1;

namespace AsdSip {

AspbStatus asdBlasSasumImpl(asdBlasHandle handle, const int64_t n, aclTensor* x, int64_t incx, aclTensor* result,
                            int64_t scaSum)
{
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas asum get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    aclFormat tensorFormat = aclFormat::ACL_FORMAT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetFormat(x, &tensorFormat), "asdBlasSasumImpl: aclGetFormat");
    ASDSIP_ECHECK(tensorFormat == aclFormat::ACL_FORMAT_ND, "blas asum get invalid x tensor format.",
                  ErrorType::ACL_ERROR_FORMAT_NOT_MATCH);
    CHECK_STATUS_WITH_ACL_RETURN(aclGetFormat(result, &tensorFormat), "asdBlasSasumImpl: aclGetFormat");
    ASDSIP_ECHECK(tensorFormat == aclFormat::ACL_FORMAT_ND, "blas asum get invalid result tensor format.",
                  ErrorType::ACL_ERROR_FORMAT_NOT_MATCH);

    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(result, &dataType), "asdBlasSasumImpl: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_FLOAT, "get wrong out tensor type.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    int64_t* storageDims = nullptr;
    uint64_t storageDimsNum = 0;

    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(x, &storageDims, &storageDimsNum),
                                 "asdBlasSasumImpl: aclGetStorageShape");
    // 先判空再解引用（issue #343）：0 维（标量）张量 dimsNum=0 且 dims 为空指针，
    // 对齐 asdInterpWithCoeff/convolve 的 #245 口径，正常路径零改动
    if (storageDims == nullptr || storageDimsNum < 1) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasSasumImpl get 0-dim tensor.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    int64_t xSize = scaSum == 0 ? *storageDims : *storageDims * ELEMENTS_EACH_COMPLEX64;
    // rank 精确收敛（issue #799）：原仅比对第 0 维时，[n,k] 首维恰为 n 的 rank>=2 输入
    // 可通过校验，kernel 按参数 n 只处理存储区前 n 个元素并返回成功（输出静默错误）；
    // 对齐 iamax issue #587 口径显式要求 1 维（复数入口按现实现语义比对 2n 载荷域），
    // 正常路径零改动
    if (storageDimsNum != 1 || xSize != n) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "get wrong in tensor num.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }

    delete[] storageDims;
    storageDims = nullptr;

    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(result, &storageDims, &storageDimsNum),
                                 "asdBlasSasumImpl: aclGetStorageShape");
    // 先判空再解引用（issue #383）：0 维（标量）张量 dimsNum=0 且 dims 可能为空指针，
    // 判空必须位于解引用之前才可达（对齐本文件 x 侧口径，正常路径零改动）
    if (storageDims == nullptr || storageDimsNum < 1) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasSasumImpl get 0-dim tensor.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    if (*storageDims != RESULT_SIZE) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_OUTPUT_NOT_MATCH) << "get wrong out tensor num.";
        return ErrorType::ACL_ERROR_OP_OUTPUT_NOT_MATCH;
    }

    delete[] storageDims;
    storageDims = nullptr;

    // 非正步长显式拒绝（issue #260，统一口径）：原静默改写为 1 返回成功，实际计算另一组连续元素，结果静默错误
    // 非约定步长显式拒绝（issue #959，对齐 copy.cpp #484 口径）：incx 虽写入 OpParam::Asum，
    // 但 SasumTiling 仅经 ConfigCommonTilingData 下发 n，CommonTilingData 无步长字段，
    // kernel 对 incx 零引用，恒按连续内存求和前 n 个元素，incx=2 等合法语义但非约定步长
    // 静默算错（docs Asum.md incx 当前约束为 1）
    ASDSIP_ECHECK(incx == 1, "blas asdBlasSasumImpl get incx <= 0 or != 1 (strided access not supported).",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    try {
        AsdSip::BlasAsumPlan& plan = dynamic_cast<AsdSip::BlasAsumPlan&>(BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "Asum plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        Status status;
        OpDesc opDesc;
        opDesc.opName = "AsumOperation";
        AsdSip::OpParam::Asum param;
        param.n = static_cast<uint32_t>(n);
        param.incx = static_cast<uint32_t>(incx);
        opDesc.specificParam = param;
        ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

        SVector<aclTensor*> asumInTensors = {x};
        SVector<aclTensor*> asumOutTensors = {result};

        status = RunAsdOpsV2(plan.GetStream(), opDesc, asumInTensors, asumOutTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(status.Ok(), status.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasAsum success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the op asum exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Asum Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasSasum(asdBlasHandle handle, const int64_t n, aclTensor* x, const int64_t incx, aclTensor* result)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasSasumImpl: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_FLOAT, "get wrong in tensor type.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    // n 上界收紧（issue #447）：实数计数入口对齐 sdot/isamax 的 INT32_MAX 口径
    // （uint32 承载不回绕且元素偏移不越 int32 正域）；报错文案同步修正为实际
    // 函数名（issue #448，原误写作复数入口名）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX, "blas asdBlasSasum get n <= 0 or n > INT32_MAX.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    ASDSIP_LOG(INFO) << "Execute asdBlasSasum success.";
    return asdBlasSasumImpl(handle, n, x, incx, result, 0);
}

AspbStatus asdBlasScasum(asdBlasHandle handle, const int64_t n, aclTensor* x, const int64_t incx, aclTensor* result)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasSasumImpl: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_COMPLEX64, "get wrong in tensor type.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    // n 上界收紧（issue #424）：复数按 ELEMENTS_EACH_COMPLEX64*n=2n 传参，n > INT32_MAX/2
    // 时 2n 越过 uint32 承载（CommonTilingData n 字段为 uint32_t，n=2^32 时 2n=2^33 回绕
    // 为 0）与 int32 元素偏移正域，静默算错，须显式拒绝（对齐 rot #344 的 2n 载荷上限口径）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX / 2, "blas asdBlasScasum get n <= 0 or n > INT32_MAX / 2.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_LOG(INFO) << "Execute asdBlasScasum success.";
    return asdBlasSasumImpl(handle, ELEMENTS_EACH_COMPLEX64 * n, x, incx, result, 1);
}

AspbStatus asdBlasMakeAsumPlan(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas MakeAsumPlan Fail.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    AsdSip::BlasAsumPlan* plan = nullptr;
    try {
        plan = new AsdSip::BlasAsumPlan();
        if (!BlasPlanCache::MakePlan(handle, plan)) {
            delete plan;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INVALID_PARAM)
                << "blas handle already bound to a plan, repeated initialization is not allowed.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Asum Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    ASDSIP_LOG(INFO) << "Execute asdBlasMakeAsumPlan success.";
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
