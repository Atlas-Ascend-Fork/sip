/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FFT_KERNEL_H
#define FFT_KERNEL_H

#include <cstdint>
#include <acl/acl.h>
#include "fft_kernel_utils.h"

namespace Fft {

// 1D FFT kernel（release 2×16×16×2×2×2 引擎，248KB UB，无 SIMT）
void FftKernelLaunch(GM_ADDR input, GM_ADDR output, GM_ADDR coeffs, GM_ADDR workspace, GM_ADDR tiling,
                     uint32_t blockDim, aclrtStream stream, int32_t ubMode = 0, int32_t mixMode = 2);

// 转置 kernel（64×64 SIMT，216KB UB）
void FftTransposeKernelLaunch(GM_ADDR input, GM_ADDR output, GM_ADDR tiling, uint32_t blockDim, aclrtStream stream,
                              int32_t vecCoreNum);

} // namespace Fft

#endif // FFT_KERNEL_H
