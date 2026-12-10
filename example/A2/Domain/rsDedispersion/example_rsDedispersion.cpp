/**
 * Copyright (c) 2026 zjianting1 All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 非相干去色散 (delay-and-sum) 示例:
//   out[d, t] = sum_i data[i, t + off(d, i)],  仅累加 0 <= t + off < nT 的部分
//   off(d, i) = trunc(4.15e3 * dm[d] * (1/f_i^2 - 1/f_ref^2) / timeReso / downTimeRate)
// 与 CPU(float64) 参考逐元素比对, 并给出耗时(median)。

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "asdsip.h"
#include "acl/acl.h"
#include "acl_meta.h"

using namespace AsdSip;

#define ASD_STATUS_CHECK(err)                            \
    do {                                                 \
        AsdSip::AspbStatus err_ = (err);                 \
        if (err_ != AsdSip::ErrorType::ACL_SUCCESS) {    \
            std::cout << "Execute failed." << std::endl; \
            return -1;                                   \
        }                                                \
    } while (0)

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

namespace {
// 命令行形状参数上限: 单维 <= 2^20, 单张量元素数 <= 2^28(fp32 约 1 GiB), 防止误传导致超大内存申请
constexpr long long kMaxDim = 1LL << 20;
constexpr long long kMaxElems = 1LL << 28;
constexpr float TIME_RESO = 0.1f; // ms / 采样
constexpr float DOWN_TIME_RATE = 1.0f;
constexpr int64_t REPEAT = 20; // 计时重复次数

// 固定种子的伪随机, 保证不同机器上结果可比
struct Lcg {
    uint64_t state{88172645463325252ULL};
    float Next()
    {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t x = static_cast<uint32_t>(state >> 33);
        return static_cast<float>(x) / static_cast<float>(1u << 31) - 1.0f; // [-1, 1)
    }
};

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto i : shape) {
        size *= i;
    }
    return size;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    const auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(T));
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ::ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed.\n");
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ::ACL_ERROR_FAILURE;
    }
    return 0;
}

// CPU float64 参考实现
void DedispersionRef(const std::vector<float>& data, const std::vector<float>& freq, const std::vector<float>& dm,
                     int64_t nF, int64_t nT, int64_t nDm, std::vector<double>& golden)
{
    const double fref = static_cast<double>(freq[static_cast<size_t>(nF - 1)]);
    golden.assign(static_cast<size_t>(nDm * nT), 0.0);
    for (int64_t d = 0; d < nDm; ++d) {
        const double dmv = static_cast<double>(dm[static_cast<size_t>(d)]);
        for (int64_t i = 0; i < nF; ++i) {
            const double f = static_cast<double>(freq[static_cast<size_t>(i)]);
            const double offD = 4.15e3 * dmv * (1.0 / (f * f) - 1.0 / (fref * fref)) / TIME_RESO / DOWN_TIME_RATE;
            const int64_t off = static_cast<int64_t>(offD);
            for (int64_t t = 0; t < nT; ++t) {
                const int64_t idx = t + off;
                if (idx < 0 || idx >= nT) {
                    continue;
                }
                golden[static_cast<size_t>(d * nT + t)] += static_cast<double>(data[static_cast<size_t>(i * nT + idx)]);
            }
        }
    }
}
} // namespace

int main(int argc, char** argv)
{
    int deviceId = 0;
    const char* envDeviceId = std::getenv("ASDSIP_DEVICE_ID");
    if (envDeviceId != nullptr) {
        deviceId = std::atoi(envDeviceId);
    }

    // 形状可命令行覆盖: nF nT nDm dmMax
    int64_t nF = 128;
    int64_t nT = 4096;
    int64_t nDm = 128;
    float dmMax = 3500.0f;
    if (argc != 1 && argc != 5) {
        LOG_PRINT("Usage: %s [nF nT nDm dmMax]\n", argv[0]);
        return 1;
    }
    if (argc == 5) {
        const long long argF = std::atoll(argv[1]);
        const long long argT = std::atoll(argv[2]);
        const long long argDm = std::atoll(argv[3]);
        const double argDmMax = std::atof(argv[4]);
        // 参数合法性: 形状必须为正, 且 nF*nT / nDm*nT 的规模受控(避免负值经 size_t 转换后申请超大内存)
        if (argF <= 0 || argT <= 0 || argDm <= 0 || argF > kMaxDim || argT > kMaxDim || argDm > kMaxDim ||
            argF * argT > kMaxElems || argDm * argT > kMaxElems || !std::isfinite(argDmMax) || argDmMax < 0.0) {
            LOG_PRINT("invalid shape: nF=%lld nT=%lld nDm=%lld dmMax=%g (require 1<=shape<=%lld, "
                      "nF*nT<=%lld, nDm*nT<=%lld, dmMax finite and >=0)\n",
                      argF, argT, argDm, argDmMax, (long long)kMaxDim, (long long)kMaxElems, (long long)kMaxElems);
            return 1;
        }
        nF = static_cast<int64_t>(argF);
        nT = static_cast<int64_t>(argT);
        nDm = static_cast<int64_t>(argDm);
        dmMax = static_cast<float>(argDmMax);
    }
    LOG_PRINT("Dedispersion example: nF=%ld nT=%ld nDm=%ld dmMax=%.1f\n", (long)nF, (long)nT, (long)nDm, dmMax);

    // ---- 构造输入: 频率 1000~1750 MHz 单调递增, dm 线性分布 ----
    std::vector<float> freq(static_cast<size_t>(nF));
    for (int64_t i = 0; i < nF; ++i) {
        freq[static_cast<size_t>(i)] = (nF == 1) ?
                                           1750.0f :
                                           1000.0f + 750.0f * static_cast<float>(i) / static_cast<float>(nF - 1);
    }
    std::vector<float> dm(static_cast<size_t>(nDm));
    for (int64_t d = 0; d < nDm; ++d) {
        dm[static_cast<size_t>(d)] = (nDm == 1) ? 0.0f : dmMax * static_cast<float>(d) / static_cast<float>(nDm - 1);
    }
    std::vector<float> data(static_cast<size_t>(nF * nT));
    Lcg rng;
    for (auto& v : data) {
        v = rng.Next();
    }
    std::vector<float> out(static_cast<size_t>(nDm * nT), 0.0f);
    std::vector<double> golden;
    DedispersionRef(data, freq, dm, nF, nT, nDm, golden);

    // ---- ACL 初始化与 tensor 创建 ----
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, return ret);

    aclTensor* tensorData = nullptr;
    aclTensor* tensorFreq = nullptr;
    aclTensor* tensorDm = nullptr;
    aclTensor* tensorOut = nullptr;
    void* dataDev = nullptr;
    void* freqDev = nullptr;
    void* dmDev = nullptr;
    void* outDev = nullptr;

    ret = CreateAclTensor(data, {nF, nT}, &dataDev, aclDataType::ACL_FLOAT, &tensorData);
    CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensor(freq, {nF}, &freqDev, aclDataType::ACL_FLOAT, &tensorFreq);
    CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensor(dm, {nDm}, &dmDev, aclDataType::ACL_FLOAT, &tensorDm);
    CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensor(out, {nDm, nT}, &outDev, aclDataType::ACL_FLOAT, &tensorOut);
    CHECK_RET(ret == 0, return ret);

    // ---- workspace: 本算子输出按 tile 唯一归属, 不需要 workspace ----
    size_t workspaceSize = 0;
    ASD_STATUS_CHECK(rsDedispersionGetWorkspaceSize(workspaceSize));
    LOG_PRINT("workspaceSize=%zu bytes\n", workspaceSize);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, static_cast<int64_t>(workspaceSize), ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // ---- warmup + 计时 ----
    ASD_STATUS_CHECK(
        rsDedispersion(tensorData, tensorFreq, tensorDm, tensorOut, TIME_RESO, DOWN_TIME_RATE, stream, workspace));
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("sync failed. ERROR: %d\n", ret); return ret);

    std::vector<float> costs;
    for (int64_t r = 0; r < REPEAT; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        ASD_STATUS_CHECK(
            rsDedispersion(tensorData, tensorFreq, tensorDm, tensorOut, TIME_RESO, DOWN_TIME_RATE, stream, workspace));
        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("sync failed. ERROR: %d\n", ret); return ret);
        const auto t1 = std::chrono::steady_clock::now();
        costs.push_back(std::chrono::duration<float, std::milli>(t1 - t0).count());
    }
    std::sort(costs.begin(), costs.end());
    const double medianMs = static_cast<double>(costs[costs.size() / 2]);

    // ---- 结果回拷 + 精度比对 ----
    const size_t outBytes = static_cast<size_t>(nDm * nT) * sizeof(float);
    ret = aclrtMemcpy(out.data(), outBytes, outDev, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("copy out failed. ERROR: %d\n", ret); return ret);

    double maxAbs = 0.0;
    double maxRel = 0.0;
    for (size_t k = 0; k < out.size(); ++k) {
        const double diff = std::fabs(static_cast<double>(out[k]) - golden[k]);
        maxAbs = std::max(maxAbs, diff);
        const double denom = std::fabs(golden[k]) > 1e-12 ? std::fabs(golden[k]) : 1e-12;
        maxRel = std::max(maxRel, diff / denom);
    }
    const double tolerance = 1e-5 * std::sqrt(static_cast<double>(nF));
    LOG_PRINT("max_abs_diff=%.3e max_rel_diff=%.3e tolerance(1e-5*sqrt(nF))=%.3e -> %s\n", maxAbs, maxRel, tolerance,
              (maxAbs <= tolerance) ? "PASS" : "FAIL");
    const double gElem = static_cast<double>(nF) * static_cast<double>(nT) * static_cast<double>(nDm);
    LOG_PRINT("median=%.4f ms, %.1f Gelem/s\n", medianMs, gElem / (medianMs * 1e6));

    // ---- 释放 ----
    aclDestroyTensor(tensorData);
    aclDestroyTensor(tensorFreq);
    aclDestroyTensor(tensorDm);
    aclDestroyTensor(tensorOut);
    aclrtFree(dataDev);
    aclrtFree(freqDev);
    aclrtFree(dmDev);
    aclrtFree(outDev);
    if (workspaceSize > 0) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
