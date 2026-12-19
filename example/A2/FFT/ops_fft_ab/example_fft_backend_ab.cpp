/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ops-fft 后端 A/B 验证样例: 同一输入分别以 internal 与 ops-fft 后端执行 C2C 1D FFT,
// 逐位比对输出并给出耗时; ops-fft 为强制请求, 能执行到对比阶段即已生效
// 用法: ./example [n] [batch]   (默认 8192 4; 950 请用混合基形状如 15000)

#include <acl/acl.h>
#include "aclnn/acl_meta.h"
#include "asdsip.h"
#include <chrono>
#include <cstdarg>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using c64 = std::complex<float>;
using namespace AsdSip;

// [AB] 输出统一走此接口并立即刷出, 避免与 slog 输出交错
static void AbLog(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
    fflush(stdout);
}

#define AB_CHECK(cond, msg)                                    \
    do {                                                       \
        if (!(cond)) {                                         \
            AbLog("[AB][FAIL] %s (line %d)\n", msg, __LINE__); \
            return false;                                      \
        }                                                      \
    } while (0)

#define AB_CHECK_MAIN(cond, msg)                               \
    do {                                                       \
        if (!(cond)) {                                         \
            AbLog("[AB][FAIL] %s (line %d)\n", msg, __LINE__); \
            return -1;                                         \
        }                                                      \
    } while (0)

// RunOnce 全程持有的 ACL 资源, 任一失败路径与正常收尾统一经 ReleaseAbRunResources 释放（issue #835）
struct AbRunResources {
    asdFftHandle handle = nullptr;
    void* wsDev = nullptr;
    aclrtStream stream = nullptr;
    void* inDev = nullptr;
    void* outDev = nullptr;
    aclTensor* inT = nullptr;
    aclTensor* outT = nullptr;
};

// 统一释放: 仅释放实际已创建/分配的资源, 释放顺序与原成功路径一致
static void ReleaseAbRunResources(AbRunResources& res)
{
    if (res.inT != nullptr) {
        aclDestroyTensor(res.inT);
    }
    if (res.outT != nullptr) {
        aclDestroyTensor(res.outT);
    }
    if (res.inDev != nullptr) {
        aclrtFree(res.inDev);
    }
    if (res.outDev != nullptr) {
        aclrtFree(res.outDev);
    }
    if (res.wsDev != nullptr) {
        aclrtFree(res.wsDev);
    }
    if (res.stream != nullptr) {
        aclrtDestroyStream(res.stream);
    }
    asdFftDestroy(res.handle);
}

#define AB_CHECK_RES(res, cond, msg)                           \
    do {                                                       \
        if (!(cond)) {                                         \
            AbLog("[AB][FAIL] %s (line %d)\n", msg, __LINE__); \
            ReleaseAbRunResources(res);                        \
            return false;                                      \
        }                                                      \
    } while (0)

// RunOnce 的执行计时主体: warmup、计时循环与双端同步, 任一步失败返回 false（资源由调用方统一释放）
static bool RunAbExecTimed(asdFftHandle handle, aclTensor* inT, aclTensor* outT, aclrtStream stream, int warmup,
                           int loops, double& msPerExec)
{
    for (int i = 0; i < warmup; i++) {
        asdFftExecC2C(handle, inT, outT);
    }
    if (aclrtSynchronizeStream(stream) != ::ACL_SUCCESS) {
        AbLog("[AB][FAIL] %s (line %d)\n", "sync stream after warmup", __LINE__);
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < loops; i++) {
        if (asdFftExecC2C(handle, inT, outT) != ErrorType::ACL_SUCCESS) {
            AbLog("[AB][FAIL] %s (line %d)\n", "asdFftExecC2C", __LINE__);
            return false;
        }
    }
    if (aclrtSynchronizeStream(stream) != ::ACL_SUCCESS) {
        AbLog("[AB][FAIL] %s (line %d)\n", "sync stream after timing", __LINE__);
        return false;
    }
    msPerExec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / loops;
    return true;
}

static bool RunOnce(int n, int batch, const std::vector<c64>& input, std::vector<c64>& output, int warmup, int loops,
                    double& msPerExec)
{
    AbRunResources res;
    AB_CHECK(asdFftCreate(res.handle) == ErrorType::ACL_SUCCESS, "asdFftCreate");
    AB_CHECK_RES(res,
                 asdFftMakePlan1D(res.handle, n, asdFftType::ASCEND_FFT_C2C, asdFftDirection::ASCEND_FFT_FORWARD,
                                  batch) == ErrorType::ACL_SUCCESS,
                 "asdFftMakePlan1D");
    size_t wsSize = 0;
    asdFftGetWorkspaceSize(res.handle, wsSize);
    if (wsSize > 0) {
        AB_CHECK_RES(res, aclrtMalloc(&res.wsDev, (int64_t)wsSize, ACL_MEM_MALLOC_HUGE_FIRST) == ::ACL_SUCCESS,
                     "malloc workspace");
    }
    asdFftSetWorkspace(res.handle, (uint8_t*)res.wsDev);
    AB_CHECK_RES(res, aclrtCreateStream(&res.stream) == ::ACL_SUCCESS, "create stream");
    asdFftSetStream(res.handle, res.stream);

    size_t bytes = input.size() * sizeof(c64);
    const int64_t shape[2] = {batch, n};
    const int64_t strides[2] = {n, 1};
    AB_CHECK_RES(res, aclrtMalloc(&res.inDev, (int64_t)bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ::ACL_SUCCESS,
                 "malloc input");
    AB_CHECK_RES(res, aclrtMalloc(&res.outDev, (int64_t)bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ::ACL_SUCCESS,
                 "malloc output");
    AB_CHECK_RES(res, aclrtMemcpy(res.inDev, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ::ACL_SUCCESS,
                 "memcpy H2D");
    res.inT = aclCreateTensor(shape, 2, ACL_COMPLEX64, strides, 0, ACL_FORMAT_ND, shape, 2, res.inDev);
    res.outT = aclCreateTensor(shape, 2, ACL_COMPLEX64, strides, 0, ACL_FORMAT_ND, shape, 2, res.outDev);

    AB_CHECK_RES(res, RunAbExecTimed(res.handle, res.inT, res.outT, res.stream, warmup, loops, msPerExec),
                 "exec timed loop");

    output.resize(input.size());
    AB_CHECK_RES(res, aclrtMemcpy(output.data(), bytes, res.outDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ::ACL_SUCCESS,
                 "memcpy D2H");

    ReleaseAbRunResources(res);
    return true;
}

// 探测当前安装包的 ops-fft 后端可用性: 建同参 plan 后做一次 exec,
// 返回接口状态码(internal-only 构建下为 ACL_ERROR_API_NOT_SUPPORT)
static AspbStatus ProbeOpsFftBackend(int n, int batch, const std::vector<c64>& input)
{
    asdFftHandle handle;
    if (asdFftCreate(handle) != ErrorType::ACL_SUCCESS) {
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    AspbStatus status = asdFftMakePlan1D(handle, n, asdFftType::ASCEND_FFT_C2C, asdFftDirection::ASCEND_FFT_FORWARD,
                                         batch);
    if (status != ErrorType::ACL_SUCCESS) {
        asdFftDestroy(handle);
        return status;
    }
    size_t wsSize = 0;
    asdFftGetWorkspaceSize(handle, wsSize);
    void* wsDev = nullptr;
    if (wsSize > 0) {
        if (aclrtMalloc(&wsDev, (int64_t)wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ::ACL_SUCCESS) {
            asdFftDestroy(handle);
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
        asdFftSetWorkspace(handle, (uint8_t*)wsDev);
    }
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    asdFftSetStream(handle, stream);

    size_t bytes = input.size() * sizeof(c64);
    const int64_t shape[2] = {batch, n};
    const int64_t strides[2] = {n, 1};
    void* inDev = nullptr;
    void* outDev = nullptr;
    // 设备内存分配失败时释放已申请资源并返回错误，避免空设备指针被后续接口使用（issue #584）
    if (aclrtMalloc(&inDev, (int64_t)bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ::ACL_SUCCESS) {
        aclrtDestroyStream(stream);
        if (wsDev != nullptr) {
            aclrtFree(wsDev);
        }
        asdFftDestroy(handle);
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    if (aclrtMalloc(&outDev, (int64_t)bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ::ACL_SUCCESS) {
        aclrtFree(inDev);
        aclrtDestroyStream(stream);
        if (wsDev != nullptr) {
            aclrtFree(wsDev);
        }
        asdFftDestroy(handle);
        return ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    aclTensor* inT = aclCreateTensor(shape, 2, ACL_COMPLEX64, strides, 0, ACL_FORMAT_ND, shape, 2, inDev);
    aclTensor* outT = aclCreateTensor(shape, 2, ACL_COMPLEX64, strides, 0, ACL_FORMAT_ND, shape, 2, outDev);

    status = asdFftExecC2C(handle, inT, outT);
    // 同步失败不得被静默吞掉：exec 已失败时保留其错误码，否则升级为内部错误（issue #584）
    if (aclrtSynchronizeStream(stream) != ::ACL_SUCCESS && status == ErrorType::ACL_SUCCESS) {
        status = ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    aclDestroyTensor(inT);
    aclDestroyTensor(outT);
    aclrtFree(inDev);
    aclrtFree(outDev);
    if (wsDev != nullptr) {
        aclrtFree(wsDev);
    }
    aclrtDestroyStream(stream);
    asdFftDestroy(handle);
    return status;
}

// 统一释放主流程 ACL 运行时与设备上下文, 保证正常退出、SKIP 与异常早退均重置实际 deviceId
struct AclDeviceScope {
    int deviceId = 0;
    bool aclInited = false;
    bool deviceSet = false;
    ~AclDeviceScope()
    {
        if (deviceSet) {
            aclrtResetDevice(deviceId);
        }
        if (aclInited) {
            aclFinalize();
        }
    }
};

int main(int argc, char** argv)
{
    int n = argc > 1 ? std::atoi(argv[1]) : 8192;
    int batch = argc > 2 ? std::atoi(argv[2]) : 4;
    AbLog("[AB] C2C 1D FFT, n=%d batch=%d (910B: n=2^k 且 256<n<32768; 950: 混合基如 15000)\n", n, batch);

    AclDeviceScope aclScope;
    AB_CHECK_MAIN(aclInit(nullptr) == ::ACL_SUCCESS, "aclInit");
    aclScope.aclInited = true;
    // 优先从环境变量 ASDSIP_DEVICE_ID 获取实际 device id(build.sh 按 CI 映射卡注入), 未设置时默认 0
    int deviceId = 0;
    const char* envDeviceId = std::getenv("ASDSIP_DEVICE_ID");
    if (envDeviceId != nullptr) {
        deviceId = std::atoi(envDeviceId);
    }
    AB_CHECK_MAIN(aclrtSetDevice(deviceId) == ::ACL_SUCCESS, "aclrtSetDevice");
    aclScope.deviceId = deviceId;
    aclScope.deviceSet = true;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<c64> input((size_t)n * batch);
    for (auto& v : input) {
        v = c64(dist(rng), dist(rng));
    }

    std::vector<c64> outInternal;
    std::vector<c64> outOpsFft;
    double msInternal = 0.0;
    double msOpsFft = 0.0;
    const int warmup = 10;
    const int loops = 100;

    try {
        // internal 侧须显式指定: 未设置时联合构建默认严格档(见 docs/ops_fft_joint_build.md 4.1)
        AB_CHECK_MAIN(setenv("SIP_FFT_BACKEND", "internal", 1) == 0, "setenv");
        AbLog("[AB] backend=internal ...\n");
        AB_CHECK_MAIN(RunOnce(n, batch, input, outInternal, warmup, loops, msInternal), "internal run");
        AbLog("[AB] internal: %.3f ms/exec\n", msInternal);

        // 同进程切换到 ops-fft 后端(后端开关为进程级环境变量, 每次 exec 实时读取)
        AB_CHECK_MAIN(setenv("SIP_FFT_BACKEND", "ops-fft", 1) == 0, "setenv");
        AbLog("[AB] backend=ops-fft ...\n");
        // internal-only 安装包(未链接 ops-fft 二进制包)按能力降级: 探测返回 API_NOT_SUPPORT
        // 时输出 SKIP 并以 0 退出, 避免默认构建的示例门禁对"后端不存在"误报失败
        AspbStatus probeStatus = ProbeOpsFftBackend(n, batch, input);
        if (probeStatus == ErrorType::ACL_ERROR_API_NOT_SUPPORT) {
            AbLog("[AB] SKIP: ops-fft backend unavailable (internal-only build), A/B compare skipped\n");
            unsetenv("SIP_FFT_BACKEND");
            return 0;
        }
        if (!RunOnce(n, batch, input, outOpsFft, warmup, loops, msOpsFft)) {
            AbLog("[AB][FAIL] ops-fft 后端不可用, asdFftExec 已报错中止(严格语义, 不回退), status=%d:\n",
                  static_cast<int>(probeStatus));
            AbLog("[AB]       当前形状未命中覆盖路径(见 README 路由表), 或本安装包为 internal-only 构建。\n");
            return -1;
        }
        unsetenv("SIP_FFT_BACKEND");
        AbLog("[AB] ops-fft: %.3f ms/exec\n", msOpsFft);
    } catch (const std::exception& e) {
        AbLog("[AB][FAIL] %s (形状不被当前平台支持?)\n", e.what());
        return -1;
    } catch (...) {
        AbLog("[AB][FAIL] unknown exception (形状不被当前平台支持?)\n");
        return -1;
    }

    bool same = outInternal.size() == outOpsFft.size() &&
                std::memcmp(outInternal.data(), outOpsFft.data(), outInternal.size() * sizeof(c64)) == 0;
    AbLog("[AB] 双后端输出%s一致 (internal %.3f ms/exec, ops-fft %.3f ms/exec)\n", same ? "逐位" : "不", msInternal,
          msOpsFft);
    AbLog("[AB] 判读: 能执行到本行即 ops-fft 已生效, 日志 'run via ops-fft kernel ... success' 为直调命中证据。\n");

    return same ? 0 : 1;
}
