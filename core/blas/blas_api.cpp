/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include "blas_common.h"

namespace AsdSip {
AspbStatus asdBlasCreate(asdBlasHandle& handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    // InitHandle 的 new/句柄注册可能因宿主内存不足抛 std::bad_alloc：在 API 边界统一
    // 翻译为错误码，异常不逃逸 AspbStatus API（issue #563，对齐 cgemm 等入口的 #131 约定）
    try {
        handle = BlasPlanCache::InitHandle();
    } catch (const std::exception& e) {
        try {
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INTERNAL_ERROR) << "Create Blas Plan failed: " << e.what();
        } catch (...) {
            // 日志格式化自身在 OOM 下可能再抛 bad_alloc，不得逃出错误码翻译路径
        }
        handle = nullptr;
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    ASDSIP_LOG(INFO) << "BlasHandle create success.";
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdBlasSetStream(asdBlasHandle handle, void* stream)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas plan does not exist.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);
    ASDSIP_ECHECK(stream != nullptr, "stream is empty.", ErrorType::ACL_ERROR_INTERNAL_ERROR);
    BlasPlan& plan = BlasPlanCache::getPlan(handle);

    plan.SetStream(stream);
    ASDSIP_LOG(INFO) << "Blas set stream success.";
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdBlasDestroy(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    if (!BlasPlanCache::isHandleLive(handle)) {
        ASDSIP_LOG(ERROR) << "blas handle invalid or already destroyed.";
        return ErrorType::ACL_ERROR_INVALID_PARAM;
    }
    if (BlasPlanCache::doesPlanExist(handle)) {
        BlasPlanCache::destroy_plan(handle);
    }
    BlasPlanCache::unregisterHandle(handle);
    delete static_cast<int*>(handle);
    ASDSIP_LOG(INFO) << "BlasHandle destroy.";
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdBlasSynchronize(asdBlasHandle handle)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas plan does not exist.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);
    BlasPlan& plan = BlasPlanCache::getPlan(handle);
    // 同步失败必须上抛错误码，不得静默吞掉（issue #177）
    if (Mki::MkiRtStreamSynchronize(plan.GetStream()) != 0) {
        ASDSIP_LOG(ERROR) << "MkiRtStreamSynchronize failed.";
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    ASDSIP_LOG(INFO) << "Blas stream synchronized.";
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdBlasGetWorkspaceSize(asdBlasHandle handle, size_t& workspaceSize)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas plan does not exist.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);
    BlasPlan& plan = BlasPlanCache::getPlan(handle);
    workspaceSize = static_cast<size_t>(plan.GetWorkspaceSize());
    // 记录需求量供 asdBlasSetWorkspace 门禁使用（issue #716，对齐 FFT 侧 #486 口径）
    plan.MarkWorkspaceSizeQueried(static_cast<int64_t>(workspaceSize));
    ASDSIP_LOG(INFO) << "Blas get workspaceSize success.";
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdBlasSetWorkspace(asdBlasHandle handle, void* workSpace)
{
    std::lock_guard<std::mutex> lock(blas_mtx);
    ASDSIP_ECHECK(BlasPlanCache::doesPlanExist(handle), "blas plan does not exist.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);
    BlasPlan& plan = BlasPlanCache::getPlan(handle);
    // 未查询需求量即绑定工作区直接拒绝（issue #716）：SetWorkspace 仅接收指针、无尺寸
    // 入参，未查询即绑定的缓冲容量语义未知，执行期 kernel 按 tiling 声明的 scratch 尺寸
    // 写入会静默越界破坏相邻显存；先 asdBlasGetWorkspaceSize 再绑定是文档契约
    ASDSIP_ECHECK(plan.HasWorkspaceSizeQueried(),
                  "workspace size has not been queried, call asdBlasGetWorkspaceSize before asdBlasSetWorkspace.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    plan.SetWorkspace((uint8_t*)workSpace);
    ASDSIP_LOG(INFO) << "Blas set workspace success.";
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
