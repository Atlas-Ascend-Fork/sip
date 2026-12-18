/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASDSIP_FFT_REAL_AXIS_H
#define ASDSIP_FFT_REAL_AXIS_H

#include <cmath>
#include <cstdint>

namespace AsdSip {
// Only axis zeros need special handling. Retain the original angle and
// evaluation order for every other component, including non-cardinal roots.
inline float RealFftCos(int64_t phase, int64_t period, double angle)
{
    if (period > 0 && period % 4 == 0) {
        const int64_t quarter = period / 4;
        if (phase == quarter || phase == period - quarter) {
            return 0.0F;
        }
    }
    return static_cast<float>(std::cos(angle));
}

inline float RealFftSin(int64_t phase, int64_t period, double angle)
{
    if (phase == 0 || (period % 2 == 0 && phase == period / 2)) {
        return 0.0F;
    }
    return static_cast<float>(std::sin(angle));
}
} // namespace AsdSip

#endif // ASDSIP_FFT_REAL_AXIS_H
