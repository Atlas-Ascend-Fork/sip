/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include "utils/assert.h"
#include "log/log.h"
#include "base_api.h"
#include "utils/ops_base.h"
#include "mul.h"
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn/opdev/common_types.h"

using namespace Mki;
using namespace AsdSip;

namespace AsdSip {
static AspbStatus GetStorageElementCount(const aclTensor* tensor, int64_t& elementCount)
{
    int64_t* storageDims = nullptr;
    uint64_t storageDimsNum = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(tensor, &storageDims, &storageDimsNum),
                                 "asdMul: aclGetStorageShape");
    if (storageDims == nullptr || storageDimsNum == 0) {
        delete[] storageDims;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdMul get 0-dim or null storage shape.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    int64_t count = 1;
    for (uint64_t i = 0; i < storageDimsNum; i++) {
        if (storageDims[i] <= 0) {
            delete[] storageDims;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "asdMul get non-positive tensor dimension.";
            return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
        }
        if (count > std::numeric_limits<int64_t>::max() / storageDims[i]) {
            delete[] storageDims;
            ASDSIP_ELOG(ErrorType::ACL_ERROR_INVALID_PARAM) << "asdMul tensor element count overflows int64.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
        count *= storageDims[i];
    }
    delete[] storageDims;
    elementCount = count;
    return ErrorType::ACL_SUCCESS;
}

AspbStatus asdMul(int n, const aclTensor* x, const aclTensor* y, aclTensor* z, void* stream, void* workspace)
{
    int64_t sizeX = 0;
    CHECK_STATUS_WITH_ACL_RETURN(GetStorageElementCount(x, sizeX), "asdMul: aclGetStorageShape");
    int64_t sizeY = 0;
    CHECK_STATUS_WITH_ACL_RETURN(GetStorageElementCount(y, sizeY), "asdMul: aclGetStorageShape");
    int64_t sizeZ = 0;
    CHECK_STATUS_WITH_ACL_RETURN(GetStorageElementCount(z, sizeZ), "asdMul: aclGetStorageShape");

    // dtype 获取改走 ACL 查询接口（issue #572 同源整改，tbs1737224 初审补充点）：原对
    // x/y/z 裸解引用 GetDataType 取 dtype，aclTensor 内部数据不完整时宿主侧未定义行为；
    // 对齐 asdInterpWithCoeff 既有口径，统一改用 aclGetDataType 并校验返回值，空指针/
    // 非法张量在 ACL 边界内返回错误码而非崩溃
    aclDataType dataTypeX = aclDataType::ACL_DT_UNDEFINED;
    aclDataType dataTypeY = aclDataType::ACL_DT_UNDEFINED;
    aclDataType dataTypeZ = aclDataType::ACL_DT_UNDEFINED;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(x, &dataTypeX), "asdMul: aclGetDataType x");
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(y, &dataTypeY), "asdMul: aclGetDataType y");
    CHECK_STATUS_WITH_ACL_RETURN(aclGetDataType(z, &dataTypeZ), "asdMul: aclGetDataType z");
    ASDSIP_ECHECK(dataTypeX == aclDataType::ACL_COMPLEX64 || dataTypeX == aclDataType::ACL_COMPLEX32,
                  "base asdMul get wrong x tensor dtype.", ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    ASDSIP_ECHECK(dataTypeY == aclDataType::ACL_COMPLEX64 || dataTypeY == aclDataType::ACL_COMPLEX32,
                  "base asdMul get wrong y tensor dtype.", ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);
    ASDSIP_ECHECK(dataTypeZ == aclDataType::ACL_COMPLEX64 || dataTypeZ == aclDataType::ACL_COMPLEX32,
                  "base asdMul get wrong z tensor dtype.", ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    ASDSIP_ECHECK(dataTypeX == dataTypeY && dataTypeY == dataTypeZ,
                  "Input x, y, z tensors must have the same data type", ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE);

    ASDSIP_ECHECK(n > 0, "base asdMul get n <= 0.", ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_ECHECK(n == sizeX && n == sizeY && n == sizeZ,
                  "Invalid tensor dimensions: parameter 'n' must be equal to sizeX, sizeY, and sizeZ.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    OpDesc opDesc;
    opDesc.opName = "MulOperation";
    AsdSip::OpParam::CMul param;
    param.n = n;
    param.cMulType = (dataTypeX == aclDataType::ACL_COMPLEX64) ? OpParam::CMul::CMulType::MUL_C64 :
                                                                 OpParam::CMul::CMulType::MUL_C32;
    opDesc.specificParam = param;
    ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << param.ToString();

    SVector<aclTensor*> inTensors{const_cast<aclTensor*>(x), const_cast<aclTensor*>(y)};
    SVector<aclTensor*> outTensors{z};

    Status status = RunAsdOpsV2(stream, opDesc, inTensors, outTensors, (uint8_t*)workspace);
    ASDSIP_ECHECK(status.Ok(), status.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

    ASDSIP_LOG(INFO) << "Execute asdMul success.";
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
