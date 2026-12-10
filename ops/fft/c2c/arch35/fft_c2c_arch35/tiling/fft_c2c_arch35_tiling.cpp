/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fft_c2c_arch35_tiling.h"
#include <limits>
#include "params/fft_c2c_arch35.h"
#include "mki/utils/platform/platform_info.h"
#include "utils/assert.h"
#include "log/log.h"

namespace AsdSip {
using namespace Mki;

namespace {
bool IsPowerOfTwo(int64_t n) { return n > 1 && (n & (n - 1)) == 0; }

bool ComputeFftC2CArch35Workspace(int64_t batchSize, int64_t fftN, int64_t& workspaceSize)
{
    if (batchSize <= 0 || fftN <= 0) {
        return false;
    }
    constexpr int64_t kBytesPerElem = static_cast<int64_t>(sizeof(float) * 4);
    if (fftN > std::numeric_limits<int64_t>::max() / kBytesPerElem ||
        batchSize > std::numeric_limits<int64_t>::max() / (fftN * kBytesPerElem)) {
        return false;
    }
    workspaceSize = batchSize * fftN * kBytesPerElem;
    return true;
}
} // namespace

AspbStatus FftC2CArch35Tiling(const LaunchParam& launchParam, KernelInfo& kernelInfo)
{
    if (Mki::PlatformInfo::Instance().GetPlatformType() == Mki::PlatformType::ASCEND_950) {
        const auto& param = AnyCast<OpParam::FftC2CArch35>(launchParam.GetParam());
        FftC2CArch35StageTilingData* tilingDataPtr = reinterpret_cast<AsdSip::FftC2CArch35StageTilingData*>(
            kernelInfo.GetTilingHostAddr());
        ASDSIP_CHECK(tilingDataPtr != nullptr, "tilingDataPtr should not be empty",
                     return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
        ASDSIP_CHECK(IsPowerOfTwo(param.fftN), "FftC2CArch35 radix-2 kernel requires power-of-two fftN",
                     return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
        int64_t workspaceSize = 0;
        ASDSIP_CHECK(ComputeFftC2CArch35Workspace(param.batchSize, param.fftN, workspaceSize),
                     "FftC2CArch35 requires positive batchSize and non-overflowing workspace size",
                     return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

        *tilingDataPtr = {};
        tilingDataPtr->batch = param.batchSize;
        tilingDataPtr->n = param.fftN;
        tilingDataPtr->nHalf = static_cast<int32_t>(param.fftN >> 1);
        tilingDataPtr->totalButterflies = param.batchSize * (param.fftN >> 1);
        tilingDataPtr->isInverse = param.isInverse;
        tilingDataPtr->outer = 1;

        uint32_t maxCore = static_cast<uint32_t>(PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR));
        if (maxCore == 0) {
            maxCore = 1;
        }

        kernelInfo.SetBlockDim(maxCore);
        kernelInfo.GetScratchSizes().push_back(workspaceSize);
        ASDSIP_LOG(DEBUG) << "KernelInfo:\n" << kernelInfo.ToString();
    }

    return AsdSip::ErrorType::ACL_SUCCESS;
}

} // namespace AsdSip
