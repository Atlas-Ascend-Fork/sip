/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "log/log_entity.h"
#include <vector>
#include <string>

namespace AsdSip {
const std::string LogLevelToString(LogLevel level)
{
    // 顺序与 LogLevel 枚举严格对齐: DEBUG(0), INFO(1), WARN(2), ERROR(3), FATAL(4)
    static std::vector<std::string> levelStrs = {"DEBUG", "INFO", "WARN", "ERROR", "FATAL"};
    size_t levelInt = static_cast<size_t>(level);
    return levelInt < levelStrs.size() ? levelStrs[levelInt] : "UNKNOWN";
}

const int LogErrCodeToInt(ErrorType errCode) { return static_cast<int>(errCode); }
} // namespace AsdSip
