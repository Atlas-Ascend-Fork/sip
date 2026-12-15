/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "caxpy.h"
#include "blas_common.h"
#include "blasplan/include/blasplan/BlasCaxpyPlan.h"

using namespace AsdSip;
using namespace Mki;

namespace AsdSip {
struct CaxpTensorParam {
    const aclTensor* x;
    const aclTensor* y;
};

AspbStatus CaxpDtypeCheck(struct CaxpTensorParam parm)
{
    auto ret = ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE;
    SIP_OP_CHECK_DTYPE_NOT_MATCH(parm.x, aclDataType::ACL_COMPLEX64, ret);
    SIP_OP_CHECK_DTYPE_NOT_MATCH(parm.y, aclDataType::ACL_COMPLEX64, ret);
    return ErrorType::ACL_SUCCESS;
}

AspbStatus CaxpShapeCheck(struct CaxpTensorParam parm, const int64_t n)
{
    // n 上界收紧（issue #451）：复数 2n 载荷入口，caxpy tiling 在 uint32 域计算
    // tilingDataPtr->n = n * COMPLEX_NUM（n=2^32 时 2n=2^33 回绕为 0），n > INT32_MAX/2 时
    // 静默算错，须显式拒绝（2n 载荷口径对齐 rot #344/#424 与 64cadc0 已修 Ccopy/Cswap）
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX / 2, "blas asdBlasCaxpy get n <= 0 or n > INT32_MAX / 2",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    SIP_OP_CHECK_NUM_NOT_MATCH(parm.x, n, ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    SIP_OP_CHECK_NUM_NOT_MATCH(parm.y, n, ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdBlasCaxpy(asdBlasHandle handle, const int64_t n, const std::complex<float>& alpha, aclTensor* x,
                        int64_t incx, aclTensor* y, int64_t incy)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas Caxpy get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    struct CaxpTensorParam parm {
        x, y
    };
    ASDSIP_CHECK(CaxpDtypeCheck(parm) == ErrorType::ACL_SUCCESS, "blas asdBlasCaxpy dtype check failed.",
                 return ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    // 透传内层实际错误码（issue #455）：n 上界校验失败透传 ACL_ERROR_INVALID_PARAM（#451 口径，可被 UT 区分防回退），
    // NUM_NOT_MATCH 路径仍为 OP_INPUT_NOT_MATCH，存量对外行为零改动
    AspbStatus shapeRet = CaxpShapeCheck(parm, n);
    ASDSIP_CHECK(shapeRet == ErrorType::ACL_SUCCESS, "blas asdBlasCaxpy shape check failed.", return shapeRet);

    // 非正步长显式拒绝（issue #260，统一口径）：原静默改写为 1 返回成功，实际计算另一组连续元素，结果静默错误
    // 非约定步长显式拒绝（issue #726，对齐 copy.cpp:85 的 !=1 口径）：incx/incy 虽写入
    // OpParam::Caxpy，但 CaxpyTilingData 无步长字段，tiling/kernel 未消费，恒按连续内存计算，
    // incx=2/incy=2 等合法语义但非约定步长静默算错（docs Caxpy.md incx/incy 当前约束为 1）
    ASDSIP_ECHECK(incx == 1, "blas asdBlasCaxpy get incx <= 0 or != 1 (strided access not supported).",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    // 非正步长显式拒绝（issue #260，统一口径）：原静默改写为 1 返回成功，实际计算另一组连续元素，结果静默错误
    ASDSIP_ECHECK(incy == 1, "blas asdBlasCaxpy get incy <= 0 or != 1 (strided access not supported).",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    try {
        AsdSip::BlasCaxpyPlan& plan = dynamic_cast<AsdSip::BlasCaxpyPlan&>(BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "Caxpy plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        Status caxpyStatus;
        OpDesc opDesc;
        opDesc.opName = "CaxpyOperation";
        AsdSip::OpParam::Caxpy param;
        param.n = static_cast<uint32_t>(n);
        param.incx = static_cast<uint32_t>(incx);
        param.incy = static_cast<uint32_t>(incy);
        param.alphaReal = alpha.real();
        param.alphaImag = alpha.imag();
        opDesc.specificParam = param;
        ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

        SVector<aclTensor*> inTensors = {x, plan.augAclTensor};
        SVector<aclTensor*> outTensors = {y};

        caxpyStatus = RunAsdOpsV2(plan.GetStream(), opDesc, inTensors, outTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(caxpyStatus.Ok(), caxpyStatus.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasCaxpy success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the op Caxpy exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Caxpy Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasMakeCaxpyPlan(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas asdBlasMakeCaxpyPlan Failed.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    AsdSip::BlasCaxpyPlan* plan = nullptr;
    try {
        plan = new AsdSip::BlasCaxpyPlan();
        if (!BlasPlanCache::MakePlan(handle, plan)) {
            delete plan;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INVALID_PARAM)
                << "blas handle already bound to a plan, repeated initialization is not allowed.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Caxpy Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    // CreateTensor 内部含可抛出 bad_alloc/length_error 的 host 侧分配路径（mask tensor 构建）。
    // 此时 plan 已绑定 handle（MakePlan 返回 true），异常须就地捕获转换为错误码并 MarkFailed，
    // 避免异常穿透 AspbStatus C 接口边界导致宿主 std::terminate（issue #827）
    try {
        if (plan->CreateTensor() != ErrorType::ACL_SUCCESS) {
            plan->MarkFailed();
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Fail to create blas asdBlasMakeCaxpyPlan mask tensor.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
    } catch (const std::exception& e) {
        plan->MarkFailed();
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR)
            << "Fail to create blas asdBlasMakeCaxpyPlan mask tensor: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
