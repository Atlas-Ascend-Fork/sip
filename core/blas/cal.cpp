/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cal.h"
#include "blas_common.h"
#include "blasplan/include/blasplan/BlasCalPlan.h"

using namespace AsdSip;
using namespace Mki;

static constexpr uint32_t ELEMENTS_EACH_COMPLEX64 = 2;
constexpr uint32_t BUFFER_SIZE16 = 16 * 1024;
namespace AsdSip {

struct CalImplParam {
    int64_t n;
    float alphaReal;
    float alphaImag;
    aclTensor* x;
    int64_t incx;
};

AspbStatus asdBlasCalImpl(OpParam::Cal::CalType calType, asdBlasHandle handle, CalImplParam implParam)
{
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas Cal get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    int64_t* storageDims = nullptr;
    uint64_t storageDimsNum = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(implParam.x, &storageDims, &storageDimsNum),
                                 "asdBlasCalImpl: aclGetStorageShape");
    // 先判空再解引用（issue #343）：0 维（标量）张量 dimsNum=0 且 dims 为空指针，
    // 对齐 asdInterpWithCoeff/convolve 的 #245 口径，正常路径零改动
    if (storageDims == nullptr || storageDimsNum < 1) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasCalImpl get 0-dim tensor.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    int64_t xSize = calType == OpParam::Cal::CalType::CAL_CSSCAL ? *storageDims * ELEMENTS_EACH_COMPLEX64 :
                                                                   *storageDims;
    // rank 精确收敛（issue #799）：原仅比对第 0 维时，[n,k] 首维恰为 n 的 rank>=2 输入
    // 可通过校验，kernel 按参数 n 只处理存储区前 n 个元素并返回成功（输出静默错误）；
    // 对齐 iamax issue #587 口径显式要求 1 维（复数入口按现实现语义比对 2n 载荷域），
    // 正常路径零改动
    if (storageDimsNum != 1 || xSize != implParam.n) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "Input size mismatch between x and implParam.n.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }

    if (storageDims != nullptr) {
        delete[] storageDims;
        storageDims = nullptr;
    }

    // 非正步长显式拒绝（issue #260，统一口径）：原静默改写为 1 返回成功，实际计算另一组连续元素，结果静默错误
    // 非约定步长显式拒绝（issue #484，对齐 cgerc/cgemv 的 !=1 口径）：校验通过后 incx
    // 未写入 OpParam::Cal、tiling/kernel 无步长消费，恒按连续内存计算，incx=2 等
    // 合法语义但非约定步长静默算错（docs Cal.md incx 当前约束为 1）
    ASDSIP_ECHECK(implParam.incx == 1,
                  "blas asdBlasCalImpl get implParam.incx <= 0 or != 1 (strided access not supported).",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    Status status;
    OpDesc opDesc;
    opDesc.opName = "CalOperation";
    AsdSip::OpParam::Cal param;
    param.n = implParam.n;
    param.alphaReal = implParam.alphaReal;
    param.alphaImag = implParam.alphaImag;
    param.calType = calType;
    opDesc.specificParam = param;
    ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

    try {
        AsdSip::BlasCalPlan& plan = dynamic_cast<AsdSip::BlasCalPlan&>(BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "Cal plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        aclTensor* mask = plan.GetAclMaskTensor();
        ASDSIP_ECHECK(mask != nullptr, "blas cal mask tensor is null!", ErrorType::ACL_ERROR_INTERNAL_ERROR);
        SVector<aclTensor*> inTensors = {implParam.x};
        SVector<aclTensor*> outTensors;
        if (calType == OpParam::Cal::CalType::CAL_CSCAL) {
            inTensors.push_back(mask);
        }

        status = RunAsdOpsV2(plan.GetStream(), opDesc, inTensors, outTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(status.Ok(), status.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasCal success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the BlasCal exception ..
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "BlasCal Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasSscal(asdBlasHandle handle, const int64_t n, const float& alpha, aclTensor* x, const int64_t incx)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasSscal: aclGetDataType");

    ASDSIP_ECHECK(dataType == aclDataType::ACL_FLOAT, "blas asdBlasSscal get wrong x tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    // n 上界收紧（issue #451）：实数计数入口对齐 sdot/isamax 的 INT32_MAX 口径
    // （uint32 承载不回绕且元素偏移不越 int32 正域）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX, "blas asdBlasSscal get n <= 0 or n > INT32_MAX.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    float alphaReal = alpha;
    float alphaImag = 0.0;
    OpParam::Cal::CalType calType = OpParam::Cal::CalType::CAL_SSCAL;

    return asdBlasCalImpl(calType, handle, {n, alphaReal, alphaImag, x, incx});
}

AspbStatus asdBlasCsscal(asdBlasHandle handle, const int64_t n, const float& alpha, aclTensor* x, const int64_t incx)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasCsscal: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_COMPLEX64, "blas asdBlasCsscal get wrong x tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    // n 上界收紧（issue #451）：复数按 ELEMENTS_EACH_COMPLEX64*n=2n 传参，n > INT32_MAX/2 时
    // 2n 越过 uint32 承载（CommonTilingData n 字段为 uint32_t，n=2^32 时 2n=2^33 回绕为 0）与
    // int32 元素偏移正域，静默算错，须显式拒绝（2n 载荷口径对齐 rot #344/#424 与 64cadc0 已修 Ccopy/Cswap）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX / 2, "blas asdBlasCsscal get n <= 0 or n > INT32_MAX / 2.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    float alphaReal = alpha;
    float alphaImag = 0.0;
    OpParam::Cal::CalType calType = OpParam::Cal::CalType::CAL_CSSCAL;
    return asdBlasCalImpl(calType, handle, {ELEMENTS_EACH_COMPLEX64 * n, alphaReal, alphaImag, x, incx});
}

AspbStatus asdBlasCscal(asdBlasHandle handle, const int64_t n, const std::complex<float>& alpha, aclTensor* x,
                        const int64_t incx)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(x != nullptr, "blas cscal tensor x is null!", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasCscal: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_COMPLEX64, "blas asdBlasCscal get wrong x tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    // n 上界收紧（issue #451）：cscal kernel 以 int32_t 读取 tiling n（vector_len）并按
    // data_offset*2 寻址（2n 载荷），n > INT32_MAX/2 时越 int32 正域静默算错，须显式拒绝
    // （2n 载荷口径对齐 rot #344/#424 与 64cadc0 已修 Ccopy/Cswap）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX / 2, "blas asdBlasCscal get n <= 0 or n > INT32_MAX / 2.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    float alphaReal = alpha.real();
    float alphaImag = alpha.imag();
    OpParam::Cal::CalType calType = OpParam::Cal::CalType::CAL_CSCAL;
    return asdBlasCalImpl(calType, handle, {n, alphaReal, alphaImag, x, incx});
}

AspbStatus asdBlasMakeCalPlan(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas asdBlasMakeCalPlan Fail.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    AsdSip::BlasCalPlan* plan = nullptr;
    try {
        plan = new AsdSip::BlasCalPlan();
        if (!BlasPlanCache::MakePlan(handle, plan)) {
            delete plan;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INVALID_PARAM)
                << "blas handle already bound to a plan, repeated initialization is not allowed.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Cal Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    // CreateTensor 内部含可抛出 bad_alloc/length_error 的 host 侧分配路径（mask tensor 构建）。
    // 此时 plan 已绑定 handle（MakePlan 返回 true），异常须就地捕获转换为错误码并 MarkFailed，
    // 避免异常穿透 AspbStatus C 接口边界导致宿主 std::terminate（issue #827）
    try {
        if (plan->CreateTensor() != ErrorType::ACL_SUCCESS) {
            plan->MarkFailed();
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Fail to create blas asdBlasCal mask tensor.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
    } catch (const std::exception& e) {
        plan->MarkFailed();
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Fail to create blas asdBlasCal mask tensor: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
