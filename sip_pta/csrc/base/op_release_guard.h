/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SIP_PTA_OP_RELEASE_GUARD_H
#define SIP_PTA_OP_RELEASE_GUARD_H

#include <atomic>
#include <memory>
#include <utility>

namespace sip_pta {

// 异常路径句柄释放护栏（issue #881，与 pytorch_npu_helper.hpp 中 EXEC_FUNC/EXEC_FUNC_NAME 宏
// 09319cf 引入的同款模式）：run 在执行 handler 前抛出（如入队失败）时 handler 不运行、
// ConvertTypes 产生的 aclTensor 句柄无人释放，catch 中按 released 标志条件兜底释放；
// handler 内 call 抛出 C++ 异常时 release 被跳过，同样由 catch 兜底。标志用
// shared_ptr<atomic<bool>> 按值捕获：生命周期随 lambda 独立于调用作用域（异步模式下置位发生
// 在执行线程、读取发生在调用线程，atomic 避免数据竞争）；ReleaseConvertTypes 对 nullptr 幂等，
// 标志同时防止 handler 已释放后的二次释放。执行顺序与 EXEC_FUNC 宏逐段对齐：
// call -> release -> 置位标志 -> check，四段均模板化注入；kaiser_window 为仓内唯一手工接入点，
// 本体依赖 torch 不可直编 UT，模板化使两条异常路径可在无 torch 依赖环境直测。
template <typename ParamsT, typename ReleaseFn, typename RunFn, typename CallFn, typename CheckFn>
inline void RunWithReleaseGuard(RunFn&& run, ParamsT params, ReleaseFn release, CallFn call, CheckFn check)
{
    auto released = std::make_shared<std::atomic<bool>>(false);
    auto handler = [params, released, release, call, check]() mutable -> int {
        const auto status = call(params);
        release(params);
        released->store(true, std::memory_order_release);
        check(status);
        return status;
    };
    try {
        run(handler);
    } catch (...) {
        if (!released->load(std::memory_order_acquire)) {
            release(params);
        }
        throw;
    }
}

} // namespace sip_pta

#endif
