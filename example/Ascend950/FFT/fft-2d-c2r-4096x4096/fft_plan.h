/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_PLAN_H
#define FFT_PLAN_H

#include <cstdint>
#include <acl/acl.h>
#include "fft_types.h"
#include "fft_tiling.h"
#include "fft_tiling_def.h"

namespace Fft {

struct FftC2R2DPlan {
    int64_t fftN;
    int32_t batch;
    int32_t deviceId;

    FftC2R2DHostTiling tiling;

    uint8_t* dCoeffs;
    size_t coeffsSize;

    uint8_t* dBWorkspace; // B0/B1 GEMM 工作区
    size_t bWorkspaceSize;

    uint8_t* dWorkspace; // 转置工作区（ws0 + ws1）
    size_t workspaceSize;

    uint8_t* dTiling;
    size_t tilingSize;

    FftC2R2DPlan()
        : fftN(0),
          batch(0),
          deviceId(0),
          dCoeffs(nullptr),
          coeffsSize(0),
          dBWorkspace(nullptr),
          bWorkspaceSize(0),
          dWorkspace(nullptr),
          workspaceSize(0),
          dTiling(nullptr),
          tilingSize(0)
    {}
};

bool FftC2R2DPlanCreate(FftC2R2DPlan& plan, int64_t fftN, int32_t batch, int32_t deviceId, int32_t cubeCoreNum);
void FftC2R2DExec(FftC2R2DPlan& plan, uint8_t* dInput, uint8_t* dOutput, aclrtStream stream, int32_t cubeCoreNum);
void FftC2R2DExecStage(FftC2R2DPlan& plan, uint8_t* dInput, uint8_t* dOutput, aclrtStream stream, int32_t cubeCoreNum,
                       int32_t stage);
void FftC2R2DPlanDestroy(FftC2R2DPlan& plan);

} // namespace Fft

#endif // FFT_PLAN_H
