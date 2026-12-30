/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef LOG_ENTITY_H
#define LOG_ENTITY_H
#include <chrono>
#include <string>
#include "utils/aspb_status.h"

namespace AsdSip {
// 级别严格单调: DEBUG < INFO < WARN < ERROR < FATAL。FATAL 同时映射 NULL 级别
// (ASCEND_GLOBAL_LOG_LEVEL=4): 宏门控 `level >= 配置级别` 依赖该单调序, 乱序会
// 反向放行 DEBUG..ERROR 并静默丢弃 FATAL (issue #928)。
enum class LogLevel { DEBUG = 0, INFO, WARN, ERROR, FATAL = 4 };

const std::string LogLevelToString(LogLevel level);
const int LogErrCodeToInt(ErrorType errCode);

struct LogEntity {
    std::chrono::system_clock::time_point time = std::chrono::system_clock::now();
    long threadId = 0;
    LogLevel level = LogLevel::DEBUG;
    ErrorType errCode = ErrorType::ACL_SUCCESS;
    const char* fileName = nullptr;
    int line = 0;
    const char* funcName = nullptr;
};
} // namespace AsdSip
#endif
