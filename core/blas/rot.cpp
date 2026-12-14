/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "rot.h"
#include "blas_common.h"

using namespace AsdSip;
using namespace Mki;

namespace AsdSip {

constexpr int64_t COMPLEX_NUM = 2;

struct RotImplParam {
    int64_t elementCount;
    aclTensor* x;
    aclTensor* y;
    float c;
    float s;
};

AspbStatus asdBlasRotImpl(OpParam::Rot::RotType rotType, asdBlasHandle handle, RotImplParam implParam)
{
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas Rot get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    int64_t* storageDims = nullptr;
    uint64_t rotStorageDimsNum = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(implParam.x, &storageDims, &rotStorageDimsNum),
                                 "asdBlasRotImpl: aclGetStorageShape");
    // 先判空再解引用（issue #343）：0 维（标量）张量 dimsNum=0 且 dims 为空指针，
    // 对齐 asdInterpWithCoeff/convolve 的 #245 口径，正常路径零改动
    if (storageDims == nullptr || rotStorageDimsNum < 1) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasRotImpl get 0-dim tensor.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    // rank 精确收敛（issue #815）：原仅比对第 0 维时，[n,k] 首维恰为 n 的 rank>=2 输入
    // 可通过校验（n*COMPLEX_NUM 恰等于 2n 载荷域），kernel 按参数 n 只处理存储区前 n 个
    // 复数元素并返回成功（输出静默错误）；对齐 iamax issue #587 口径显式要求 1 维，
    // 正常路径零改动
    if (rotStorageDimsNum != 1 ||
        *storageDims * COMPLEX_NUM !=
            implParam.elementCount) { // 先判空再解引用（issue #343）：0 维（标量）张量 dimsNum=0 且 dims 为空指针，
        // 对齐 asdInterpWithCoeff/convolve 的 #245 口径，正常路径零改动
        if (storageDims == nullptr || rotStorageDimsNum < 1) {
            delete[] storageDims;
            storageDims = nullptr;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasRotImpl get 0-dim tensor.";
            return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
        }

        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "blas asdBlasRotImpl get wrong x tensor num.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }

    delete[] storageDims;
    storageDims = nullptr;

    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(implParam.y, &storageDims, &rotStorageDimsNum),
                                 "asdBlasRotImpl: aclGetStorageShape");
    // 先判空再解引用（issue #383）：y 侧原缺 0 维判空防护，0 维（标量）张量 dimsNum=0
    // 且 dims 可能为空指针，直接解引用有宿主崩溃风险（对齐本文件 x 侧口径补齐）
    if (storageDims == nullptr || rotStorageDimsNum < 1) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdBlasRotImpl get 0-dim tensor.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    // y 侧同口径（issue #815）：y 与 x 同为旋转向量，rank>=2 的 [n,k] 同样静默通过
    if (rotStorageDimsNum != 1 || *storageDims * COMPLEX_NUM != implParam.elementCount) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "blas asdBlasRotImpl get wrong y tensor num.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }

    if (storageDims != nullptr) {
        delete[] storageDims;
        storageDims = nullptr;
    }

    try {
        AsdSip::BlasPlan& plan = dynamic_cast<AsdSip::BlasPlan&>(BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "Rot plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        OpDesc opDesc;
        opDesc.opName = "RotOperation";
        AsdSip::OpParam::Rot param;
        param.elementCount = implParam.elementCount;
        param.cosValue = implParam.c;
        param.sinValue = implParam.s;
        param.rotType = rotType;
        opDesc.specificParam = param;
        ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

        SVector<aclTensor*> inTensors{implParam.x, implParam.y};
        SVector<aclTensor*> outTensors{};

        Status status = RunAsdOpsV2(plan.GetStream(), opDesc, inTensors, outTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(status.Ok(), status.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasRot success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the op rot exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Rot Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasCsrot(asdBlasHandle handle, const int64_t n, aclTensor* x, const int64_t incx, aclTensor* y,
                        const int64_t incy, const float& c, const float& s)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasCsrot: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_COMPLEX64, "blas asdBlasCsrot get wrong x tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(y, &dataType), "asdBlasCsrot: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_COMPLEX64, "blas asdBlasCsrot get wrong y tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    // 步长校验（issue #247）：RotImplParam 不携带步长字段、内核按连续 n 个元素
    // 处理，incx/incy != 1 时按 BLAS 语义传入将静默算错；原仅对 <=0 打日志，
    // 现显式拒绝非 1 步长（含非正值），与 cgerc/cgemv 的口径一致
    ASDSIP_ECHECK(incx == 1, "blas asdBlasCsrot get incx != 1 (strided access not supported).",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_ECHECK(incy == 1, "blas asdBlasCsrot get incy != 1 (strided access not supported).",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    // 上限收紧（issue #344）：tiling elementCount 字段为 int32 位宽，host 按 COMPLEX_NUM*n
    // 下发，n > INT32_MAX/2 时 2n 溢出为负，内核静默空转、接口假成功；
    // 对齐 sswap/cswap 的 uint32 上限语义
    ASDSIP_ECHECK(n > 0 && n <= INT32_MAX / 2, "blas asdBlasCsrot get n <= 0 or n > INT32_MAX / 2.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    float cosValue = c;
    float sinValue = s;
    OpParam::Rot::RotType rolType = OpParam::Rot::RotType::ROT_CSROT;
    RotImplParam param = {COMPLEX_NUM * n, x, y, cosValue, sinValue};
    return asdBlasRotImpl(rolType, handle, param);
}

AspbStatus asdBlasMakeRotPlan(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas MakeRotPlan Fail.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    AsdSip::BlasPlan* plan = nullptr;
    try {
        plan = new AsdSip::BlasPlan();
        if (!BlasPlanCache::MakePlan(handle, plan)) {
            delete plan;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INVALID_PARAM)
                << "blas handle already bound to a plan, repeated initialization is not allowed.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Rot Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
