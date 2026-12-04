
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <mki/utils/status/status.h>
#include "mki/utils/platform/platform_info.h"
#include "utils/assert.h"
#include "log/log.h"
#include "strmm.h"
#include "strmm_tiling_data.h"
#include "strmm_tiling.h"

constexpr int32_t K_FACTOR_1024 = 1024;
namespace AsdSip {
using namespace Mki;

AsdSip::AspbStatus StrmmTiling(const LaunchParam& launchParam, KernelInfo& kernelInfo)
{
    void* tilingData = kernelInfo.GetTilingHostAddr();

    StrmmTilingData* tilingDataPtr = (StrmmTilingData*)(tilingData);

    ASDSIP_CHECK(tilingData != nullptr, "tilingDataPtr should not be empty",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    uint32_t cubeCoreNum = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_CUBE);
    if (cubeCoreNum == 0) {
        cubeCoreNum = 1;
    }

    OpParam::Strmm param = AnyCast<OpParam::Strmm>(launchParam.GetParam());

    uint32_t side = param.side;
    uint32_t uplo = param.uplo;
    uint32_t transa = param.transLeft;
    uint32_t transb = param.transRight;
    uint32_t m = param.m;
    uint32_t n = param.n;
    uint32_t k = param.k;
    uint32_t lessFlag = param.lessFlag;
    float alpha = param.alpha;

    tilingDataPtr->side = side;
    tilingDataPtr->uplo = uplo;
    tilingDataPtr->transa = transa;
    tilingDataPtr->transb = transb;
    tilingDataPtr->m = m;
    tilingDataPtr->n = n;
    tilingDataPtr->k = k;
    tilingDataPtr->lessFlag = lessFlag;
    tilingDataPtr->alpha = alpha;

    // 三角掩码预传递的暂存量（issue #721）：side=LEFT 掩码矩阵为 m*m，side=RIGHT 为 n*n，
    // AIV 掩码写 workspace、AIC 读 workspace，scratch 按掩码矩阵字节数 + 原有 1KB 余量分配；
    // triDim 上限 INT32_MAX/2 防 triDim*triDim*4 溢出 int64 正域（与 #462 家族口径一致）
    constexpr uint32_t STRMM_TRIDIM_MAX = 2147483647u / 2;
    uint32_t triDim = (side == 0) ? m : n;
    ASDSIP_CHECK(triDim > 0 && triDim <= STRMM_TRIDIM_MAX, "StrmmTiling get tri matrix dim invalid",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    int64_t maskBytes = static_cast<int64_t>(triDim) * static_cast<int64_t>(triDim) * sizeof(float) + K_FACTOR_1024;

    kernelInfo.SetBlockDim(cubeCoreNum); // 16 * 16 matmul, use single cube core.
    kernelInfo.GetScratchSizes().push_back(maskBytes);
    ASDSIP_LOG(DEBUG) << "KernelInfo:\n" << kernelInfo.ToString();

    return AsdSip::ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
