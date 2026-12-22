/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// RunWithReleaseGuard 异常路径句柄释放护栏 UT（issue #881）：kaiser_window.cpp 为仓内唯一手工
// ConvertTypes 接入点，本体依赖 torch/pybind 不可直编 UT（口径同 test_fftmixcache.cpp 先例说明），
// 护栏逻辑抽为 torch-free 模板头 sip_pta/csrc/base/op_release_guard.h 后在此直测两条异常路径
// （run 在执行 handler 前抛出 / call 抛出）与正常路径、标志防二次释放契约。
// 本文件随 fft 同款 framework 目录 aux_source_directory 自动注册，无需改 CMake。

#include <stdexcept>

#include <gtest/gtest.h>

#include "../../../../sip_pta/csrc/base/op_release_guard.h"

namespace {

struct GuardMock {
    int callCount = 0;
    int releaseCount = 0;
    int checkCount = 0;
    int lastStatus = -1;
    int lastHandle = -1;
    int callStatus = 0; // call 正常返回值
    bool callThrows = false;
    bool runThrowsBeforeHandler = false;
    bool runThrowsAfterHandler = false;
    bool checkThrows = false;
};

// 仿 ConvertTypes 产物：句柄值参与释放计数断言
struct FakeParams {
    int handle = 7;
};

// run 仿体：RunOpApiV2/SetCustomHandler 契约（handler 无参调用、同步执行）
struct MockRun {
    GuardMock* mock;
    explicit MockRun(GuardMock* m) : mock(m) {}
    template <typename Handler>
    void operator()(Handler&& handler) const
    {
        if (mock->runThrowsBeforeHandler) {
            throw std::runtime_error("enqueue failed before handler");
        }
        (void)handler();
        if (mock->runThrowsAfterHandler) {
            throw std::runtime_error("throw after handler ran");
        }
    }
};

GuardMock MakeGuardMock() { return GuardMock{}; }

void RunGuard(GuardMock& mock)
{
    FakeParams params;
    sip_pta::RunWithReleaseGuard(
        MockRun(&mock), params, [&mock](FakeParams&) { mock.releaseCount++; },
        [&mock](FakeParams& p) {
            mock.callCount++;
            mock.lastHandle = p.handle;
            if (mock.callThrows) {
                throw std::runtime_error("kernel call failed");
            }
            return mock.callStatus;
        },
        [&mock](int status) {
            mock.checkCount++;
            mock.lastStatus = status;
            if (mock.checkThrows) {
                throw std::runtime_error("check failed");
            }
        });
}

} // namespace

// 正常路径：call -> release -> check 各执行一次，无异常
TEST(TestOpReleaseGuard, NormalPathReleasesOnceInsideHandler)
{
    GuardMock mock = MakeGuardMock();
    RunGuard(mock);
    EXPECT_EQ(mock.callCount, 1);
    EXPECT_EQ(mock.releaseCount, 1);
    EXPECT_EQ(mock.checkCount, 1);
    EXPECT_EQ(mock.lastStatus, 0);
    EXPECT_EQ(mock.lastHandle, 7);
}

// 异常路径 A（issue #881）：run 在执行 handler 前抛出（如入队失败），handler 不运行，
// catch 按未置位标志兜底释放一次并原样重抛
TEST(TestOpReleaseGuard, RunThrowsBeforeHandlerReleasesInCatch)
{
    GuardMock mock = MakeGuardMock();
    mock.runThrowsBeforeHandler = true;
    EXPECT_THROW(RunGuard(mock), std::runtime_error);
    EXPECT_EQ(mock.callCount, 0);
    EXPECT_EQ(mock.checkCount, 0);
    EXPECT_EQ(mock.releaseCount, 1);
}

// 异常路径 B（issue #881）：call 抛出 C++ 异常，handler 内 release 被跳过，
// catch 按未置位标志兜底释放一次并原样重抛
TEST(TestOpReleaseGuard, CallThrowsReleasesInCatch)
{
    GuardMock mock = MakeGuardMock();
    mock.callThrows = true;
    EXPECT_THROW(RunGuard(mock), std::runtime_error);
    EXPECT_EQ(mock.callCount, 1);
    EXPECT_EQ(mock.checkCount, 0);
    EXPECT_EQ(mock.releaseCount, 1);
}

// handler 完整执行后 run 再抛出：标志已置位，catch 不二次释放（ReleaseConvertTypes 幂等约定前置防线）
TEST(TestOpReleaseGuard, RunThrowsAfterHandlerNoDoubleRelease)
{
    GuardMock mock = MakeGuardMock();
    mock.runThrowsAfterHandler = true;
    EXPECT_THROW(RunGuard(mock), std::runtime_error);
    EXPECT_EQ(mock.callCount, 1);
    EXPECT_EQ(mock.releaseCount, 1);
    EXPECT_EQ(mock.checkCount, 1);
}

// check（TORCH_CHECK 同位置）抛出：release 已在 check 前完成、标志已置位，catch 不二次释放
TEST(TestOpReleaseGuard, CheckThrowsNoDoubleRelease)
{
    GuardMock mock = MakeGuardMock();
    mock.checkThrows = true;
    EXPECT_THROW(RunGuard(mock), std::runtime_error);
    EXPECT_EQ(mock.callCount, 1);
    EXPECT_EQ(mock.releaseCount, 1);
    EXPECT_EQ(mock.checkCount, 1);
}

// call 返回失败码：无异常抛出时失败码经 check 透传（kaiser_window 侧 TORCH_CHECK 据此报错）
TEST(TestOpReleaseGuard, FailureStatusForwardedToCheck)
{
    GuardMock mock = MakeGuardMock();
    mock.callStatus = 500000;
    RunGuard(mock);
    EXPECT_EQ(mock.lastStatus, 500000);
    EXPECT_EQ(mock.releaseCount, 1);
    EXPECT_EQ(mock.checkCount, 1);
}
