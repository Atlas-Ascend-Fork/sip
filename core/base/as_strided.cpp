/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "utils/assert.h"
#include "log/log.h"
#include "base_inner_api.h"
#include "utils/ops_base.h"
#include "aclnnop/aclnn_copy.h"
#include "acl_meta.h"

using namespace Mki;
using namespace AsdSip;

namespace AsdSip {
namespace {
void SafeDestroyAclTensor(aclTensor*& tensor)
{
    if (tensor != nullptr) {
        (void)aclDestroyTensor(tensor);
        tensor = nullptr;
    }
}

class AclTensorGuard {
public:
    explicit AclTensorGuard(aclTensor*& tensor) : tensor_(tensor) {}
    ~AclTensorGuard() { SafeDestroyAclTensor(tensor_); }

    AclTensorGuard(const AclTensorGuard&) = delete;
    AclTensorGuard& operator=(const AclTensorGuard&) = delete;

private:
    aclTensor*& tensor_;
};
} // namespace

AspbStatus AsStrided(const Tensor& inTensor, Tensor& outTensor, SVector<int64_t> size, SVector<int64_t> stride,
                     void* stream, int64_t offset, uint8_t* deviceBuffer)
{
    Tensor tmpTensor = inTensor;

    tmpTensor.desc.dims = size;
    tmpTensor.desc.offset = offset;

    auto strideData = stride.data();
    std::vector<int64_t> strideVec(stride.size());
    strideVec.assign(strideData, strideData + stride.size());

    outTensor.desc = {tmpTensor.desc.dtype, tmpTensor.desc.format, size, {}, 0};

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclTensor* inAclTensor = nullptr;
    aclTensor* outAclTensor = nullptr;
    AclTensorGuard inGuard(inAclTensor);
    AclTensorGuard outGuard(outAclTensor);
    toAclTensor(tmpTensor, inAclTensor, strideVec);
    if (inAclTensor == nullptr) {
        ASDSIP_LOG(ERROR) << "Fail to convert in mki tensor to acltensor.";
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    toAclTensor(outTensor, outAclTensor);
    if (outAclTensor == nullptr) {
        ASDSIP_LOG(ERROR) << "Fail to convert out mki tensor to acltensor.";
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    auto ret = aclnnInplaceCopyGetWorkspaceSize(outAclTensor, inAclTensor, &workspaceSize, &executor);
    if (ret != ::ACL_SUCCESS) {
        ASDSIP_LOG(ERROR) << "aclnnInplaceCopyGetWorkspaceSize failed. ERROR: " << ret;
        // 补齐 executor 销毁（issue #814）：GetWorkspaceSize 失败时 executor 已创建但未进入
        // 二阶段执行（ACLNN 未接管），调用方仍持有所有权，须显式释放（对齐 mat_mul 既有口径）；
        // 二阶段执行后的销毁归属 ACLNN（!702 非复用执行器约定），不在此处理
        if (executor != nullptr) {
            aclDestroyAclOpExecutor(executor);
            executor = nullptr;
        }
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    ret = aclnnInplaceCopy(deviceBuffer, workspaceSize, executor, stream);
    if (ret != ::ACL_SUCCESS) {
        ASDSIP_LOG(ERROR) << "aclnnInplaceCopy failed. ERROR: " << ret;
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    // ACLNN releases non-repeatable executors in the second phase.
    // Destroying this executor again caused a double free in the AsStrided path (PR #200).
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
