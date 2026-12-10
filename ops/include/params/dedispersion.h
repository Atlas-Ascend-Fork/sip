/**
 * Copyright (c) 2026 zjianting1 All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASDSIP_PARAMS_DEDISPERSION_H
#define ASDSIP_PARAMS_DEDISPERSION_H

#include <cstdint>
#include <sstream>
#include <string>

namespace AsdSip {
namespace OpParam {

/**
 * 非相干去色散 (incoherent dedispersion, delay-and-sum)
 *
 *   out[d, t] = sum_i data[i, t + off(d, i)]        (0 <= t + off < nT 的部分才累加)
 *   off(d, i) = trunc(4.15e3 * dm[d] * (1/f_i^2 - 1/f_ref^2) / timeReso / downTimeRate)
 *   f_ref     = freq[nF-1]
 *
 * 输入:
 *   data : (nF, nT)  float32, 频率 × 时间
 *   freq : (nF)      float32, 每个通道的中心频率(单位 MHz), 单调不减
 *   dm   : (nDm)     float32, 色散量序列(单位 pc·cm^-3)
 * 输出:
 *   out  : (nDm, nT) float32
 */
struct Dedispersion {
    float timeReso{1.0f};     // ms / 采样
    float downTimeRate{1.0f}; // 时间降采样倍数, <=0 视为 1

    bool operator==(const Dedispersion& other) const
    {
        return (this->timeReso == other.timeReso) && (this->downTimeRate == other.downTimeRate);
    }

    std::string ToString() const
    {
        std::stringstream ss;
        ss << "timeReso:" << timeReso << ", downTimeRate:" << downTimeRate;
        return ss.str();
    }
};
} // namespace OpParam
} // namespace AsdSip

#endif // ASDSIP_PARAMS_DEDISPERSION_H
