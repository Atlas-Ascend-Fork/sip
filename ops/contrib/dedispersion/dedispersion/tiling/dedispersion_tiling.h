/**
 * Copyright (c) 2026 zjianting1 All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_SIP_DEDISPERSION_TILING_H
#define ASCEND_SIP_DEDISPERSION_TILING_H

#include <mki/launch_param.h>
#include "mki/kernel_info.h"
#include "utils/aspb_status.h"

namespace AsdSip {
using namespace Mki;
AsdSip::AspbStatus DedispersionTiling(const LaunchParam& launchParam, KernelInfo& kernelInfo);
} // namespace AsdSip

#endif // ASCEND_SIP_DEDISPERSION_TILING_H
