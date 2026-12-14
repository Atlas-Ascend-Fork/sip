/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "copy.h"
#include "blas_common.h"
#include "blasplan/include/blasplan/BlasCopyPlan.h"

using namespace AsdSip;
using namespace Mki;

constexpr int DOUBLE = 2;
namespace AsdSip {

struct CopyImplParam {
    int64_t n;
    aclTensor* x;
    int64_t incx;
    aclTensor* y;
    int64_t incy;
};

AspbStatus asdBlasCopyImpl(asdBlasHandle handle, CopyImplParam implParam, int64_t cCopy)
{
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas Copy get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    int64_t* storageDims = nullptr;
    uint64_t copyStorageDimsNum = 0;
    int64_t checkSize = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(implParam.x, &storageDims, &copyStorageDimsNum),
                                 "asdBlasCopyImpl: aclGetStorageShape");
    // 先判空再解引用（issue #343）：0 维（标量）张量 dimsNum=0 且 dims 为空指针，
    // 对齐 asdInterpWithCoeff/convolve 的 #245 口径，正常路径零改动
    if (storageDims == nullptr || copyStorageDimsNum < 1) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasCopyImpl get 0-dim tensor.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    checkSize = cCopy == 1 ? *storageDims * DOUBLE : *storageDims;
    // rank 精确收敛（issue #799）：原仅比对第 0 维时，[n,k] 首维恰为 n 的 rank>=2 输入
    // 可通过校验，kernel 按参数 n 只处理存储区前 n 个元素并返回成功（输出静默错误）；
    // 对齐 iamax issue #587 口径显式要求 1 维（复数入口按现实现语义比对 2n 载荷域），
    // 正常路径零改动；错误码沿用本文件既有 OP_OUTPUT_NOT_MATCH 口径
    if (copyStorageDimsNum != 1 || checkSize != implParam.n) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_OUTPUT_NOT_MATCH) << "blas asdBlasCopyImpl get wrong x tensor num.";
        return ErrorType::ACL_ERROR_OP_OUTPUT_NOT_MATCH;
    }

    delete[] storageDims;
    storageDims = nullptr;

    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(implParam.y, &storageDims, &copyStorageDimsNum),
                                 "asdBlasCopyImpl: aclGetStorageShape");
    // 先判空再解引用（issue #383）：0 维（标量）张量 dimsNum=0 且 dims 可能为空指针，
    // 判空必须位于 checkSize 解引用之前才可达（对齐本文件 x 侧口径，正常路径零改动）
    if (storageDims == nullptr || copyStorageDimsNum < 1) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasCopyImpl get 0-dim tensor.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    checkSize = cCopy == 1 ? *storageDims * DOUBLE : *storageDims;
    // y 侧同口径（issue #799）：y 与 x 同为 copy 输入张量，rank>=2 的 [n,k] 同样静默通过
    if (copyStorageDimsNum != 1 || checkSize != implParam.n) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_OUTPUT_NOT_MATCH) << "blas asdBlasCopyImpl get wrong y tensor num.";
        return ErrorType::ACL_ERROR_OP_OUTPUT_NOT_MATCH;
    }

    if (storageDims != nullptr) {
        delete[] storageDims;
        storageDims = nullptr;
    }
    ASDSIP_ECHECK(implParam.n > 0, "blas asdBlasCopyImpl get n <= 0.", ErrorType::ACL_ERROR_INVALID_PARAM);

    // 非正步长显式拒绝（issue #260，统一口径）：原静默改写为 1 返回成功，实际计算另一组连续元素，结果静默错误
    // 非约定步长显式拒绝（issue #484，对齐 cgerc/cgemv 的 !=1 口径）：incx/incy 均未
    // 写入 OpParam::Copy，tiling/kernel 无步长消费，恒按连续内存计算，incx=2/incy=2
    // 等合法语义但非约定步长静默算错（docs Copy.md incx/incy 当前约束为 1）
    ASDSIP_ECHECK(implParam.incx == 1,
                  "blas asdBlasCopyImpl get implParam.incx <= 0 or != 1 (strided access not supported).",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_ECHECK(implParam.incy == 1,
                  "blas asdBlasCopyImpl get implParam.incy <= 0 or != 1 (strided access not supported).",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    OpDesc opDesc;
    opDesc.opName = "CopyOperation";
    AsdSip::OpParam::Copy param;
    param.n = implParam.n;
    opDesc.specificParam = param;
    SVector<aclTensor*> inTensors{implParam.x};
    SVector<aclTensor*> outTensors{implParam.y};
    ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

    try {
        AsdSip::BlasCopyPlan& plan = dynamic_cast<AsdSip::BlasCopyPlan&>(BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "Copy plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        Status status = RunAsdOpsV2(plan.GetStream(), opDesc, inTensors, outTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(status.Ok(), status.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasCopy success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the op copy exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Copy Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasScopy(asdBlasHandle handle, const int64_t n, aclTensor* x, const int64_t incx, aclTensor* y,
                        const int64_t incy)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasScopy: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_FLOAT, "blas asdBlasScopy get wrong x tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(y, &dataType), "asdBlasScopy: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_FLOAT, "blas asdBlasScopy get wrong y tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    // n 上界收紧（issue #447）：实数计数入口对齐 sdot/isamax 的 INT32_MAX 口径
    // （uint32 承载不回绕且元素偏移不越 int32 正域）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX, "blas asdBlasScopy get n <= 0 or n > INT32_MAX.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    CopyImplParam param = {n, x, incx, y, incy};
    return asdBlasCopyImpl(handle, param, 0);
}

AspbStatus asdBlasCcopy(asdBlasHandle handle, const int64_t n, aclTensor* x, const int64_t incx, aclTensor* y,
                        const int64_t incy)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasCcopy: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_COMPLEX64, "blas asdBlasCcopy get wrong x tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(y, &dataType), "asdBlasCcopy: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_COMPLEX64, "blas asdBlasCcopy get wrong y tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    // n 上界收紧（issue #444）：复数按 DOUBLE*n=2n 传参，n > INT32_MAX/2 时 2n 越过
    // uint32 承载（CommonTilingData n 字段为 uint32_t，n=2^32 时 2n=2^33 回绕为 0）与
    // int32 元素偏移正域，静默算错，须显式拒绝（对齐 #424 的 2n 载荷上限口径）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX / 2, "blas asdBlasCcopy get n <= 0 or n > INT32_MAX / 2.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    CopyImplParam param = {DOUBLE * n, x, incx, y, incy};
    return asdBlasCopyImpl(handle, param, 1);
}

AspbStatus asdBlasMakeCopyPlan(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas MakeCopyPlan Fail.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    AsdSip::BlasCopyPlan* plan = nullptr;
    try {
        plan = new AsdSip::BlasCopyPlan();
        if (!BlasPlanCache::MakePlan(handle, plan)) {
            delete plan;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INVALID_PARAM)
                << "blas handle already bound to a plan, repeated initialization is not allowed.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Copy Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
