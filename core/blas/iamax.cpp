/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "iamax.h"
#include "blas_common.h"
#include "blasplan/include/blasplan/BlasIamaxPlan.h"

using namespace AsdSip;
using namespace Mki;

static constexpr uint32_t RESULT_SIZE = 1;

namespace AsdSip {

struct IamaxImplParam {
    int64_t n;
    aclTensor* x;
    int64_t incx;
    aclTensor* result;
    int64_t dtype;
};

AspbStatus asdBlasIamaxImpl(asdBlasHandle handle, IamaxImplParam implParam)
{
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas Iamax get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    int64_t* storageDims = nullptr;
    uint64_t iamaxStorageDimsNum = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(implParam.x, &storageDims, &iamaxStorageDimsNum),
                                 "asdBlasIamaxImpl: aclGetStorageShape");
    // 先判空再解引用（issue #343）：0 维（标量）张量 dimsNum=0 且 dims 为空指针，
    // 对齐 asdInterpWithCoeff/convolve 的 #245 口径，正常路径零改动
    if (storageDims == nullptr || iamaxStorageDimsNum < 1) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasIamaxImpl get 0-dim tensor.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    // rank 与元素数精确收敛（issue #587）：tiling 侧 tensorLen 取 dims[sizeNum-1]（末维），
    // 原仅比对第 0 维等于 n 时，[8,4]、n=8 的 rank>=2 输入可通过校验并按末维 4 静默计算，
    // 返回错误的 max-abs 索引；对齐 copy/dot/asum 同族 numel 精确匹配口径并显式要求
    // 1 维 [n]（dimsNum==1 拦截 [8,1] 这类 numel 恰好等于 n 的多维输入）
    if (iamaxStorageDimsNum != 1 || *storageDims != implParam.n) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "blas asdBlasIamaxImpl get wrong x tensor num.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }

    delete[] storageDims;
    storageDims = nullptr;

    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(implParam.result, &storageDims, &iamaxStorageDimsNum),
                                 "asdBlasIamaxImpl: aclGetStorageShape");
    // 先判空再解引用（issue #383）：0 维（标量）张量 dimsNum=0 且 dims 可能为空指针，
    // 判空必须位于解引用之前才可达（对齐本文件 x 侧口径，正常路径零改动）
    if (storageDims == nullptr || iamaxStorageDimsNum < 1) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasIamaxImpl get 0-dim tensor.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    // result 同步收敛（issue #587）：仅看首维时 [1,1] 等多维 result 可通过校验，
    // 要求 1 维 [1]，与 x 侧口径一致
    if (iamaxStorageDimsNum != 1 || *storageDims != RESULT_SIZE) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "blas asdBlasIamaxImpl get wrong result tensor num.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }

    if (storageDims != nullptr) {
        delete[] storageDims;
        storageDims = nullptr;
    }

    try {
        AsdSip::BlasIamaxPlan& plan = dynamic_cast<AsdSip::BlasIamaxPlan&>(BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "Iamax plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        // 非法 n/incx 显式拒绝（issue #254，方案 b）：原将局部 implParam.result
        // 指向 plan 内部张量后返回成功，用户 result 从未被写入（未初始化输出）；
        // 对齐 #243/#247 的非法参数拒绝口径
        ASDSIP_ECHECK(implParam.n > 0 && implParam.incx == 1, "blas asdBlasIamax get n <= 0 or incx != 1.",
                      ErrorType::ACL_ERROR_INVALID_PARAM);

        aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
        CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(implParam.x, &dataType), "asdBlasIamaxImpl: aclGetDataType");
        if ((dataType == aclDataType::ACL_FLOAT && implParam.dtype != 0) ||
            (dataType == aclDataType::ACL_COMPLEX64 && implParam.dtype != 1)) {
            ASDSIP_ELOG(ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE)
                << "blas asdBlasIamaxImpl x.dtype do not match dtype";
            return ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE;
        }

        OpDesc opDesc;
        opDesc.opName = "IamaxOperation";
        AsdSip::OpParam::Iamax param;
        param.n = implParam.n;
        param.incx = implParam.incx;
        param.dtype = implParam.dtype;
        opDesc.specificParam = param;
        ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

        SVector<aclTensor*> inTensors{implParam.x};
        SVector<aclTensor*> outTensors{implParam.result};
        Status iamaxStatus = RunAsdOpsV2(plan.GetStream(), opDesc, inTensors, outTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(iamaxStatus.Ok(), iamaxStatus.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasIamax success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the op iamax exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Iamax Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasIsamax(asdBlasHandle handle, const int64_t n, aclTensor* x, const int64_t incx, aclTensor* result)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasIsamax: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_FLOAT, "blas asdBlasIsamax get wrong x tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(result, &dataType), "asdBlasIsamax: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_INT32, "blas asdBlasIsamax get wrong result tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    // n 上界收紧（issue #424）：原仅 impl 层 n>0 校验，n >= 2^32 时 tiling 侧
    // static_cast<uint32_t>（iamax tiling numberElements 为 uint32_t）回绕后按错误
    // 长度计算；上限取 INT32_MAX（=UINT32_MAX/2，issue 主口径）：uint32 承载不回绕
    // 且元素偏移不越 int32 正域（rot #344 的 INT32_MAX/2 系 2n 载荷 + int32
    // elementCount 特例，iamax 为实数计数承载，不适用）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX, "blas asdBlasIsamax get n <= 0 or n > INT32_MAX.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    return asdBlasIamaxImpl(handle, {n, x, incx, result, 0});
}

AspbStatus asdBlasIcamax(asdBlasHandle handle, const int64_t n, aclTensor* x, const int64_t incx, aclTensor* result)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasIcamax: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_COMPLEX64, "blas asdBlasIcamax get wrong x tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(result, &dataType), "asdBlasIcamax: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_INT32, "blas asdBlasIcamax get wrong result tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    // n 上界收紧（issue #424）：原仅 impl 层 n>0 校验，n >= 2^32 时 tiling 侧
    // static_cast<uint32_t>（iamax tiling numberElements 为 uint32_t）回绕后按错误
    // 长度计算；上限取 INT32_MAX（=UINT32_MAX/2，issue 主口径）：uint32 承载不回绕
    // 且元素偏移不越 int32 正域（rot #344 的 INT32_MAX/2 系 2n 载荷 + int32
    // elementCount 特例，iamax 为实数计数承载，不适用）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX, "blas asdBlasIcamax get n <= 0 or n > INT32_MAX.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    return asdBlasIamaxImpl(handle, {n, x, incx, result, 1});
}

AspbStatus asdBlasMakeIamaxPlan(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas MakeIamaxPlan Fail.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    AsdSip::BlasIamaxPlan* plan = nullptr;
    try {
        plan = new AsdSip::BlasIamaxPlan();
        if (!BlasPlanCache::MakePlan(handle, plan)) {
            delete plan;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INVALID_PARAM)
                << "blas handle already bound to a plan, repeated initialization is not allowed.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Iamax Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    // CreateTensor 内部含可抛出 bad_alloc/length_error 的 host 侧分配路径（mask tensor 构建）。
    // 此时 plan 已绑定 handle（MakePlan 返回 true），异常须就地捕获转换为错误码并 MarkFailed，
    // 避免异常穿透 AspbStatus C 接口边界导致宿主 std::terminate（issue #827）
    try {
        if (plan->CreateTensor() != ErrorType::ACL_SUCCESS) {
            plan->MarkFailed();
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Fail to create blas asdBlasMakeIamaxPlan mask tensor.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
    } catch (const std::exception& e) {
        plan->MarkFailed();
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR)
            << "Fail to create blas asdBlasMakeIamaxPlan mask tensor: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
