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
#include "strmv_tiling_data.h"
#include "strmv.h"
#include "strmv_tiling.h"

namespace AsdSip {
using namespace Mki;

constexpr uint32_t CORE_SPLIT_NUM = 128;

AsdSip::AspbStatus StrmvTiling(const LaunchParam& launchParam, KernelInfo& kernelInfo)
{
    void* tilingData = kernelInfo.GetTilingHostAddr();

    StrmvTilingData* tilingDataPtr = (StrmvTilingData*)(tilingData);

    ASDSIP_CHECK(tilingData != nullptr, "tilingDataPtr should not be empty",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    uint32_t cubeCoreNum = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_CUBE);

    // 矩阵阶改用入口已校验的 API 参数（issue #798）：host 入口 StrmvShapeCheck 已精确
    // 校验 A 为 2 维 [n,n] 且 StrmvCheckAndMapParam 强制 lda == n，param.lda 即校验后的
    // 矩阵阶 n；原取 inTensor.dims.at(0) 在维度校验缺失时（1 维 [n*n] 输入 dims[0]=n*n）
    // kernel 按错误大阶访存，对 A/workspace/x 越界读写，tiling 不再依赖未校验的张量维度
    OpParam::Strmv param = AnyCast<OpParam::Strmv>(launchParam.GetParam());
    uint32_t matSizeN = param.lda; // 阶
    uint32_t m0 = CORE_SPLIT_NUM;  // 128 分核
    uint32_t m0TileNumOfM = (matSizeN + m0 - 1) / m0;
    uint32_t usedCubeCoreNum = m0TileNumOfM; // 需要的cube core 个数
    usedCubeCoreNum = usedCubeCoreNum < cubeCoreNum ? usedCubeCoreNum : cubeCoreNum;
    if (usedCubeCoreNum == 0) {
        usedCubeCoreNum = 1;
    }

    uint32_t lda = param.lda;
    uint32_t incx = param.incx;

    tilingDataPtr->matSizeN = matSizeN;
    tilingDataPtr->uplo = param.uplo;
    tilingDataPtr->trans = param.trans;
    tilingDataPtr->diag = param.diag;
    tilingDataPtr->lda = lda;
    tilingDataPtr->incx = incx;
    tilingDataPtr->m0 = m0;

    constexpr uint64_t bytes1k = 1024;
    uint64_t workspaceSize = static_cast<uint64_t>(matSizeN) * static_cast<uint64_t>(sizeof(float)) + bytes1k;
    kernelInfo.SetBlockDim(usedCubeCoreNum); // 16 * 16 matmul
    kernelInfo.GetScratchSizes().push_back(workspaceSize);
    ASDSIP_LOG(DEBUG) << "KernelInfo:\n" << kernelInfo.ToString();

    return AsdSip::ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
