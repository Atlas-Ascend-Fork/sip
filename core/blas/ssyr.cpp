/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ssyr.h"
#include "blas_common.h"

using namespace AsdSip;
using namespace Mki;

namespace AsdSip {
// A = alpha * x * x.T + A
AspbStatus asdBlasSsyr(asdBlasHandle handle, asdBlasFillMode_t uplo, const int64_t n, const float& alpha, aclTensor* x,
                       const int64_t incx, aclTensor* A, const int64_t lda)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas Ssyr get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    int64_t* storageDims = nullptr;
    uint64_t ssyrStorageDimsNum = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(x, &storageDims, &ssyrStorageDimsNum),
                                 "asdBlasSsyr: aclGetStorageShape");
    // 维度数校验（issue #250，对齐 strmv 口径）：原仅比较首维值，[n, m] 等
    // 多维张量可通过校验，内核按 1 维向量取前 n 个元素静默算错
    if (storageDims == nullptr || ssyrStorageDimsNum != 1 || *storageDims != n) {
        delete[] storageDims;
        storageDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "blas asdBlasSsyr get wrong x tensor num.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    delete[] storageDims;
    storageDims = nullptr;

    // 对齐 ssyr2 的校验模式：A 必须为 (n, n)，防止元素数不足 n*n 时 kernel 越界写（issue #130）
    SIP_OP_CHECK_SHAPE_NOT_MATCH(A, (std::vector<int64_t>{n, n}), ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataType), "asdBlasSsyr: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_FLOAT, "blas asdBlasSsyr get wrong x tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(A, &dataType), "asdBlasSsyr: aclGetDataType");
    ASDSIP_ECHECK(dataType == aclDataType::ACL_FLOAT, "blas asdBlasSsyr get wrong A tensor dtype.",
                  ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    ASDSIP_ECHECK(n > 0, "blas asdBlasSsyr get n <= 0.", ErrorType::ACL_ERROR_INVALID_PARAM);

    // 上界校验（issue #345）：:92 static_cast<uint32_t>(n)/(incx)，超 2^32-1 时
    // 回绕为错误维度/步长下传内核
    // n 上限收紧（issue #462）：实数计数入口对齐 sdot/isamax 的 INT32_MAX 口径
    ASDSIP_ECHECK(n <= INT32_MAX, "blas asdBlasSsyr get n > INT32_MAX.", ErrorType::ACL_ERROR_INVALID_PARAM);

    // 非法枚举显式拒绝（issue #345，对齐 cgemm 的 trans 校验口径）：原三目映射把
    // 超出枚举域的 uplo 静默映射为 UPPER，按错误模式计算并返回成功
    ASDSIP_ECHECK(
        uplo == asdBlasFillMode_t::ASDBLAS_FILL_MODE_UPPER || uplo == asdBlasFillMode_t::ASDBLAS_FILL_MODE_LOWER,
        "blas asdBlasSsyr get invalid uplo enum.", ErrorType::ACL_ERROR_INVALID_PARAM);

    // 负/零步长显式拒绝（issue #243）：内核不支持负步长遍历，原仅打日志后
    // static_cast<uint32_t>(incx) 将负值回绕为超大步长传入内核，产生非法寻址；
    // 对齐 ssyr2/asum 的 <=0 拦截口径
    // 非约定步长显式拒绝（issue #484，对齐 cgerc/cgemv 的 !=1 口径）：incx 写入
    // OpParam 后 tiling/kernel 从不消费（ssyr_tiling.cpp 无 incx 引用），恒按连续
    // 内存计算，incx=2 等合法语义但非约定步长静默算错（docs Ssyr.md incx 当前约束为 1）
    ASDSIP_ECHECK(incx == 1, "blas asdBlasSsyr get incx <= 0 or != 1 (strided access not supported).",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    // 非法 leading dimension 显式拒绝（issue #385，对齐本文件 incx 显式拒绝口径）：
    // 原 lda <= 0 仅打日志后继续执行，非法输入得到"成功"返回，结果静默错误
    // 非约定 leading dimension 显式拒绝（issue #484，对齐 cgemv #461 的 lda==m 口径）：
    // lda 未进 OpParam、tiling/kernel 恒按紧凑布局计算，lda != n 时与 A 形状 (n, n)
    // 契约不可同时满足，静默算错（docs Ssyr.md lda 当前约束为 n）
    ASDSIP_ECHECK(lda == n, "blas asdBlasSsyr get lda <= 0 or lda != n.", ErrorType::ACL_ERROR_INVALID_PARAM);

    try {
        AsdSip::BlasPlan& plan = dynamic_cast<AsdSip::BlasPlan&>(BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "Ssyr plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        Status status;
        OpDesc opDesc;
        opDesc.opName = "SsyrOperation";
        AsdSip::OpParam::Ssyr param;

        uint32_t uploFlag = (uplo == asdBlasFillMode_t::ASDBLAS_FILL_MODE_LOWER) ? 0 : 1;
        param = {uploFlag, static_cast<uint32_t>(n), static_cast<uint32_t>(incx), alpha};
        opDesc.specificParam = param;
        ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

        SVector<aclTensor*> ssyrInTensors{x};
        SVector<aclTensor*> ssyrOutTensors{A};

        status = RunAsdOpsV2(plan.GetStream(), opDesc, ssyrInTensors, ssyrOutTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(status.Ok(), status.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasSsyr success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the op ssyr exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Ssyr Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasMakeSsyrPlan(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas MakeSsyrPlan Fail.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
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
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Ssyr Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    // CreateTensor 内部含可抛出 bad_alloc/length_error 的 host 侧分配路径（mask tensor 构建）。
    // 此时 plan 已绑定 handle（MakePlan 返回 true），异常须就地捕获转换为错误码并 MarkFailed，
    // 避免异常穿透 AspbStatus C 接口边界导致宿主 std::terminate（issue #827）
    try {
        if (plan->CreateTensor() != ErrorType::ACL_SUCCESS) {
            plan->MarkFailed();
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Fail to create blas asdBlasMakeSsyrPlan mask tensor.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
    } catch (const std::exception& e) {
        plan->MarkFailed();
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR)
            << "Fail to create blas asdBlasMakeSsyrPlan mask tensor: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
