/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>

#include "cgemv.h"
#include "blas_common.h"
#include "blasplan/include/blasplan/BlasCgemvPlan.h"

using namespace AsdSip;
using namespace Mki;

constexpr int TWO = 2;
constexpr int BASE_BLOCK_SIZE = 1024;
namespace AsdSip {

struct CgemvTensorParam {
    const aclTensor* A;
    const aclTensor* x;
    const aclTensor* y;
};

AspbStatus asdBlasCgemvParamCheck(int64_t m, int64_t n, int64_t lda, int64_t incx, int64_t incy)
{
    // m/n 上限对齐复数 2n 载荷家族口径（issue #462）：cgemv 三张量均为 COMPLEX64，
    // m、n 计复数元素数，上限取 INT32_MAX / 2 保证标量载荷 2m/2n 不越过 INT32_MAX；
    // 置于 paramCheck 使越界与家族入口一致返回 INVALID_PARAM（ShapeCheck 失败会被
    // 外层包装统一映射为 OP_INPUT_NOT_MATCH，无法区分上限越界与元素数不匹配）
    ASDSIP_ECHECK(m > 0 && n > 0 && m <= INT32_MAX / 2 && n <= INT32_MAX / 2,
                  "blas asdBlasCgemv get m <= 0 || n <= 0 or m or n > INT32_MAX / 2.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    // lda 校验（issue #461）：列主序 A[m,n] 各列起始偏移按 j*lda 步进，lda != m 时
    // 与 CgemvShapeCheck 的 A 元素数 = m*n 契约不可同时满足：0 < lda < m 列区间重叠且
    // 寻址不覆盖全部 m*n 元素，静默算错；lda > m 时第 j 列起始偏移 j*lda 越过 m*n 元素
    // 存储，设备侧越界读。两种偏差均显式拒绝，仅放行 lda == m 紧凑布局
    ASDSIP_ECHECK(lda > 0 && lda == m, "blas asdBlasCgemv get lda <= 0 or lda != m.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_ECHECK(incx == 1, "blas asdBlasCgemv get incx != 1.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK(incy == 1, "blas asdBlasCgemv get incy != 1.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    return ErrorType::ACL_SUCCESS;
}

AspbStatus CgemvDtypeCheck(struct CgemvTensorParam parm)
{
    auto ret = ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE;
    SIP_OP_CHECK_DTYPE_NOT_MATCH(parm.A, aclDataType::ACL_COMPLEX64, ret);
    SIP_OP_CHECK_DTYPE_NOT_MATCH(parm.x, aclDataType::ACL_COMPLEX64, ret);
    SIP_OP_CHECK_DTYPE_NOT_MATCH(parm.y, aclDataType::ACL_COMPLEX64, ret);
    return ErrorType::ACL_SUCCESS;
}

AspbStatus CgemvShapeCheck(struct CgemvTensorParam parm, const int64_t m, const int64_t n)
{
    // m/n 上限与正负校验在 paramCheck 完成（INVALID_PARAM 口径），此处仅校验元素数
    SIP_OP_CHECK_NUM_NOT_MATCH(parm.A, m * n, ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    SIP_OP_CHECK_NUM_NOT_MATCH(parm.x, n, ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    SIP_OP_CHECK_NUM_NOT_MATCH(parm.y, m, ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdBlasCgemv(asdBlasHandle handle, asdBlasOperation_t trans, const int64_t m, const int64_t n,
                        const std::complex<float>& alpha, aclTensor* A, const int64_t lda, aclTensor* x,
                        const int64_t incx, const std::complex<float>& beta, aclTensor* y, const int64_t incy)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas cgemv get cached plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    struct CgemvTensorParam parm {
        A, x, y
    };
    ASDSIP_CHECK(asdBlasCgemvParamCheck(m, n, lda, incx, incy) == ErrorType::ACL_SUCCESS,
                 "blas asdBlasCgemv param check failed.", return ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_CHECK(CgemvDtypeCheck(parm) == ErrorType::ACL_SUCCESS, "blas asdBlasCgemv dtype check failed.",
                 return ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    ASDSIP_CHECK(CgemvShapeCheck(parm, m, n) == ErrorType::ACL_SUCCESS, "blas asdBlasCgemv shape check failed.",
                 return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);

    try {
        AsdSip::BlasCgemvPlan& plan = dynamic_cast<AsdSip::BlasCgemvPlan&>(BlasPlanCache::getPlan(handle));
        ASDSIP_ECHECK(plan.IsInitialized(), "Cgemv plan init Error!.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

        Status status;

        // y = alpha * A * x + beta * y
        OpDesc opDesc;
        opDesc.opName = "CgemvOperation";
        AsdSip::OpParam::Cgemv param;

        ASDSIP_ECHECK(plan.GetyInAclTensor() != nullptr && plan.GetAclMaskTensor() != nullptr,
                      "blas Cgemv mask tensor is null.", ErrorType::ACL_ERROR_INVALID_PARAM);

        int64_t gTrans = -1;
        if (trans == asdBlasOperation_t::ASDBLAS_OP_N) {
            gTrans = 0;
        } else if (trans == asdBlasOperation_t::ASDBLAS_OP_T) {
            gTrans = 1;
        } else if (trans == asdBlasOperation_t::ASDBLAS_OP_C) {
            gTrans = TWO;
        }

        // 非法枚举显式拒绝（issue #265）：原哨兵 -1 透传内核按 OP_C 静默计算
        ASDSIP_ECHECK(gTrans != -1, "blas asdBlasCgemv get invalid trans enum.", ErrorType::ACL_ERROR_INVALID_PARAM);
        param = {gTrans, m, n, lda, incx, incy, alpha, beta};
        opDesc.specificParam = param;
        ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

        // 执行期刷新 y 快照（issue #281）：yInTensor 是建 plan 时的 D2D 拷贝，缓存命中后
        // 从不更新，beta != 0 的迭代调用会以第一次调用前的 y 原始值作 beta*y 输入，
        // 结果静默错误。SetyInTensor 支持重复调用（内部先释放旧设备内存）
        if (plan.GetyInAclTensor() == nullptr || plan.GetAclMaskTensor() == nullptr) {
            ASDSIP_ECHECK(false, "blas Cgemv mask tensor is null.", ErrorType::ACL_ERROR_INVALID_PARAM);
        }
        AspbStatus refreshStatus = plan.SetyInTensor(y);
        ASDSIP_ECHECK(refreshStatus == ErrorType::ACL_SUCCESS, "blas Cgemv refresh y snapshot failed.",
                      ErrorType::ACL_ERROR_INTERNAL_ERROR);

        SVector<aclTensor*> inTensors{A, x, plan.GetyInAclTensor(), plan.GetAclMaskTensor()};
        SVector<aclTensor*> outTensors{y};

        status = RunAsdOpsV2(plan.GetStream(), opDesc, inTensors, outTensors, plan.GetWorkspace());
        ASDSIP_ECHECK(status.Ok(), status.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

        ASDSIP_LOG(INFO) << "Execute asdBlasCgemv success.";
        return ErrorType::ACL_SUCCESS;
    } catch (std::bad_cast& e) {
        // Handle the exception
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Cgemv Error: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
}

AspbStatus asdBlasMakeCgemvPlan(asdBlasHandle handle, asdBlasOperation_t trans, const int64_t m, const int64_t n,
                                aclTensor* y, const int64_t incy)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(handle != nullptr, "blas Cgemv Make Plan failed.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    // 重复绑定守卫：handle 只能初始化一次，防止 MakePlan 对已绑定 handle 静默失败导致 UAF（issue #129）
    ASDSIP_ECHECK(!BlasPlanCache::doesPlanExist(handle),
                  "blas handle already bound to a plan, repeated initialization is not allowed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    // m/n 上限对齐复数 2n 载荷家族口径（issue #462），与入口 CgemvShapeCheck 双点位同口径
    ASDSIP_ECHECK(m > 0 && n > 0 && m <= INT32_MAX / 2 && n <= INT32_MAX / 2,
                  "blas asdBlasMakeCgemvPlan get m <= 0 || n <= 0 or m > INT32_MAX / 2 or n > INT32_MAX / 2.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_ECHECK(y != nullptr, "blas Cgemv y is nullptr.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK(incy == 1, "blas Cgemv get incy != 1.", ErrorType::ACL_ERROR_INTERNAL_ERROR);

    // 异常安全（issue #171，与 cgemm 同款）：plan 由局部 unique_ptr 持有至
    // MakePlan 成功，避免 insert 抛出时 double-free；handle 归调用方所有，
    // 不在此删除；异常翻译为错误码返回，不逃逸 AspbStatus API
    std::unique_ptr<AsdSip::BlasCgemvPlan> planHolder;
    AsdSip::BlasCgemvPlan* plan = nullptr;
    try {
        planHolder.reset(new AsdSip::BlasCgemvPlan(trans, m, n, y, incy));
        if (!BlasPlanCache::MakePlan(handle, planHolder.get())) {
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Cgemv Plan failed: insert to cache failed.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
        // MakePlan 成功：缓存已接管所有权，release 解除 planHolder 持有避免 double-free；
        // 失败路径 return 时 planHolder 析构自动释放（缓存未接管，无泄漏）
        plan = planHolder.release();
    } catch (const std::exception& e) {
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Make Cgemv Plan failed: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    // CreateTensor 内部含可抛出 bad_alloc/length_error 的 host 侧分配路径（mask tensor 构建）。
    // 此时 plan 已绑定 handle（MakePlan 返回 true），异常须就地捕获转换为错误码并 MarkFailed，
    // 避免异常穿透 AspbStatus C 接口边界导致宿主 std::terminate（issue #827）
    try {
        if (plan->CreateTensor() != ErrorType::ACL_SUCCESS) {
            plan->MarkFailed();
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Fail to create blas asdBlasMakeCgemvPlan mask tensor.";
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
    } catch (const std::exception& e) {
        plan->MarkFailed();
        ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR)
            << "Fail to create blas asdBlasMakeCgemvPlan mask tensor: " << e.what();
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    plan->MarkInitialized();
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
