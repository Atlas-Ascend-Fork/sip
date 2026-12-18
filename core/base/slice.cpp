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
#include "aclnnop/aclnn_slice.h"
#include "acl_meta.h"

using namespace Mki;
using namespace AsdSip;

namespace AsdSip {

static void DestroySliceResources(aclTensor* inAclTensor, aclTensor* outAclTensor, aclOpExecutor* executor)
{
    if (inAclTensor != nullptr) {
        aclDestroyTensor(inAclTensor);
    }
    if (outAclTensor != nullptr) {
        aclDestroyTensor(outAclTensor);
    }
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
}

AspbStatus Slice(const Tensor& inTensor, Tensor& outTensor, int64_t dim, int64_t start, int64_t end, int64_t step,
                 void* stream, uint8_t* deviceBuffer)
{
    ASDSIP_ECHECK(dim >= 0 && dim < static_cast<int64_t>(inTensor.desc.dims.size()),
                  "Slice: dim must be in [0, dims.size())", ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_ECHECK(step > 0, "Slice: step must be > 0", ErrorType::ACL_ERROR_INVALID_PARAM);
    const int64_t dimSize = inTensor.desc.dims.at(dim);
    ASDSIP_ECHECK(start >= 0 && start < end && end <= dimSize, "Slice: require 0 <= start < end <= dims[dim]",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    SVector<int64_t> outDims = inTensor.desc.dims;
    outDims.at(dim) = 1 + (end - start - 1) / step;

    outTensor.desc = {inTensor.desc.dtype, inTensor.desc.format, outDims, {}, 0};

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclTensor* inAclTensor = nullptr;
    aclTensor* outAclTensor = nullptr;
    toAclTensor(inTensor, inAclTensor);
    if (inAclTensor == nullptr) {
        ASDSIP_LOG(ERROR) << "Fail to convert in mki tensor to acltensor.";
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    toAclTensor(outTensor, outAclTensor);
    if (outAclTensor == nullptr) {
        aclDestroyTensor(inAclTensor);
        ASDSIP_LOG(ERROR) << "Fail to convert out mki tensor to acltensor.";
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    auto ret = aclnnSliceGetWorkspaceSize(inAclTensor, dim, start, end, step, outAclTensor, &workspaceSize, &executor);
    if (ret != ::ACL_SUCCESS) {
        ASDSIP_LOG(ERROR) << "aclnnSliceGetWorkspaceSize failed. ERROR: " << ret;
        DestroySliceResources(inAclTensor, outAclTensor, executor);
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    if (workspaceSize > 0 && deviceBuffer == nullptr) {
        ASDSIP_LOG(ERROR) << "Slice: deviceBuffer is null for non-zero workspaceSize " << workspaceSize;
        DestroySliceResources(inAclTensor, outAclTensor, executor);
        return ErrorType::ACL_ERROR_INVALID_PARAM;
    }

    ret = aclnnSlice(deviceBuffer, workspaceSize, executor, stream);
    if (ret != ::ACL_SUCCESS) {
        ASDSIP_LOG(ERROR) << "aclnnSlice failed. ERROR: " << ret;
        DestroySliceResources(inAclTensor, outAclTensor, nullptr);
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    DestroySliceResources(inAclTensor, outAclTensor, nullptr);
    ASDSIP_LOG(INFO) << "Execute Slice success.";
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
