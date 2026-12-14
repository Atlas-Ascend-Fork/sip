/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * fft_mmad_main.cpp — fft_mmad 复用自测壳（薄壳）
 *
 * 目的：验证 fft_mmad_ops.h 的三件套（MmadInitFlags / MmadInitW / RunMmadToUb）
 *   在独立环境下的正确性。本壳不做任何 GEMM 逻辑，GEMM 全在 ops.h 里；这里只负责
 *   定义 __mix__(1,2) 单测核（按 fft_mmad_ops.h 约定的调用序列）+ host 侧 bin IO/CLI。
 *
 * 计算:  C[b] = W @ B[b]   (b = 0..batch-1)
 *   W:  32×32   FP32，常驻 L0A（加载一次全程复用）
 *   B:  [batch, 32, 512] 每片整块进 L1B → L0B
 *   O1: AIV0 输出 C[b][:, 0:256]   (batch, 32, 256)
 *   O2: AIV1 输出 C[b][:, 256:512] (batch, 32, 256)
 *
 * 精度自测见同目录 run_test.sh（配合 gen_data.py，MARE < 2e-5）。
 */

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <acl/acl.h>

#include "fft_mmad_ops.h"

#ifndef ACL_CHECK
#define ACL_CHECK(status)                                                                   \
    do {                                                                                    \
        aclError __ret = (status);                                                          \
        if (__ret != ACL_ERROR_NONE) {                                                      \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclError=" << __ret << std::endl; \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)
#endif

// ── CrossCoreSync mode 2：AIC SetFlag → 两 AIV Wait；两 AIV SetFlag → AIC Wait ──
constexpr uint64_t SYNC_MODE = 2;
constexpr uint64_t SYNC_AIC_TO_AIV = 0; // done：AIC 数据已写入 AIV UB
constexpr uint64_t SYNC_AIV_TO_AIC = 1; // ready：AIV 已可接收下一轮

// Tiling 数据（host 与 kernel 共享）
struct MmadTilingData {
    uint32_t batch;
};

// ═══════════════════════════════════════════════════════════════════════════
// 单测核：内部完全复用 fft_mmad_ops.h 的三件套（调用序列与 ops.h 约定一致）
// ═══════════════════════════════════════════════════════════════════════════
CATLASS_GLOBAL __mix__(1, 2) void FftMmadSelfTestKernel(GM_ADDR gmW, GM_ADDR gmB, GM_ADDR gmO1, GM_ADDR gmO2,
                                                        GM_ADDR tiling)
{
    __gm__ MmadTilingData* td = (__gm__ MmadTilingData*)tiling;
    uint32_t batch = td->batch;

    Arch::Resource<FftMmad::MmadArchTag> resource;

    if ASCEND_IS_AIC {
        AscendC::SetHF32Mode(false);

        FftMmad::MmadInitFlags();
        FftMmad::MmadInitW(resource, (__gm__ float*)gmW, /*wOffset=*/0, /*wSlot=*/0);

        for (uint32_t b = 0; b < batch; b++) {
            // 跨核：等 AIV 就绪（其 UB 可被 Fixpipe 覆盖）
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE2>(SYNC_AIV_TO_AIC);

            LocalTensor<FftMmad::MmadElement> ubGemm = resource.ubBuf.template GetBufferByByte<FftMmad::MmadElement>(0);
            int64_t bOff = static_cast<int64_t>(b) * FftMmad::MM_K * FftMmad::MM_N;
            FftMmad::RunMmadToUb(resource, (__gm__ float*)gmB, bOff, /*wSlot=*/0, ubGemm);

            // 跨核：通知 AIV 数据就绪
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_AIC_TO_AIV);
        }
    }

    if ASCEND_IS_AIV {
        uint32_t subIdx = AscendC::GetSubBlockIdx();
        LocalTensor<FftMmad::MmadElement> ubBuf = resource.ubBuf.template GetBufferByByte<FftMmad::MmadElement>(0);
        __gm__ FftMmad::MmadElement* base = (subIdx == 0) ? (__gm__ FftMmad::MmadElement*)gmO1 :
                                                            (__gm__ FftMmad::MmadElement*)gmO2;

        constexpr int32_t EV_MTE = 0; // MTE3（写 GM）→ MTE2（可接收下一轮）

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EV_MTE);

        for (uint32_t b = 0; b < batch; b++) {
            // 等上一轮 UB→GM 完成（首轮直接过）
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EV_MTE);
            AscendC::PipeBarrier<PIPE_MTE2>();

            // 跨核：通知 AIC 可计算
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE2>(SYNC_AIV_TO_AIC);

            // 跨核：等 AIC 算完（Fixpipe 已写本 AIV 半列 C）
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(SYNC_AIC_TO_AIV);

            // MTE3：UB 半列 → GM O1/O2[b]
            GlobalTensor<FftMmad::MmadElement> gmOut_b;
            gmOut_b.SetGlobalBuffer(base + static_cast<int64_t>(b) * FftMmad::MM_M * FftMmad::MM_HALF_N);
            AscendC::DataCopy(gmOut_b, ubBuf, FftMmad::MM_M * FftMmad::MM_HALF_N);
            AscendC::PipeBarrier<PIPE_MTE3>();

            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EV_MTE);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EV_MTE);
    }
}

static void FftMmadSelfTestLaunch(GM_ADDR gmW, GM_ADDR gmB, GM_ADDR gmO1, GM_ADDR gmO2, GM_ADDR tiling,
                                  aclrtStream stream)
{
    constexpr uint32_t workBuff = 216 * 1024;
    FftMmadSelfTestKernel<<<1, workBuff, stream>>>(gmW, gmB, gmO1, gmO2, tiling);
}

// ═══════════════════════════════════════════════════════════════════════════
// Host 侧：bin IO + CLI
// ═══════════════════════════════════════════════════════════════════════════
static bool ReadBin(const std::string& path, std::vector<float>& data, size_t expectedFloats)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Cannot open: " << path << std::endl;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff rawBytes = f.tellg();
    if (!f || rawBytes < 0) {
        std::cerr << "Cannot stat size: " << path << std::endl;
        return false;
    }
    const size_t bytes = static_cast<size_t>(rawBytes);
    f.seekg(0, std::ios::beg);
    if (bytes != expectedFloats * sizeof(float)) {
        std::cerr << "Size mismatch: " << path << " got " << bytes << "B, expected " << expectedFloats * sizeof(float)
                  << "B" << std::endl;
        return false;
    }
    data.resize(expectedFloats);
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    if (!f) {
        std::cerr << "Read failed: " << path << std::endl;
        return false;
    }
    return true;
}

static bool WriteBin(const std::string& path, const std::vector<float>& data)
{
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Cannot create: " << path << std::endl;
        return false;
    }
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    return f.good();
}

static void PrintHelp(const char* prog)
{
    std::cerr << "Usage: " << prog << " <batch> <w.bin> <b.bin> <o1.bin> <o2.bin> <device_id>\n"
              << "  M=32 K=32 N=512 hardcoded\n"
              << "  w.bin:  32x32 float\n"
              << "  b.bin:  batch x 32 x 512 float\n"
              << "  o1.bin: batch x 32 x 256 float (AIV0 output)\n"
              << "  o2.bin: batch x 32 x 256 float (AIV1 output)\n";
}

int main(int argc, const char** argv)
{
    if (argc < 7) {
        PrintHelp(argv[0]);
        return 1;
    }

    uint32_t batch = static_cast<uint32_t>(std::atoi(argv[1]));
    std::string wPath = argv[2], bPath = argv[3], o1Path = argv[4], o2Path = argv[5];
    int32_t deviceId = std::atoi(argv[6]);

    std::cout << "=== fft_mmad self-test ===" << std::endl;
    std::cout << "  batch=" << batch << " M=" << FftMmad::MM_M << " K=" << FftMmad::MM_K << " N=" << FftMmad::MM_N
              << " device=" << deviceId << std::endl;

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(deviceId));
    aclrtStream stream{nullptr};
    ACL_CHECK(aclrtCreateStream(&stream));

    std::vector<float> hostW(FftMmad::MM_M * FftMmad::MM_K);
    std::vector<float> hostB(static_cast<size_t>(batch) * FftMmad::MM_K * FftMmad::MM_N);
    if (!ReadBin(wPath, hostW, FftMmad::MM_M * FftMmad::MM_K) ||
        !ReadBin(bPath, hostB, static_cast<size_t>(batch) * FftMmad::MM_K * FftMmad::MM_N)) {
        return 1;
    }

    size_t sizeO1 = static_cast<size_t>(batch) * FftMmad::MM_M * FftMmad::MM_HALF_N * sizeof(float);

    uint8_t* devW{nullptr};
    uint8_t* devB{nullptr};
    uint8_t* devO1{nullptr};
    uint8_t* devO2{nullptr};
    uint8_t* devTiling{nullptr};
    size_t sizeW = hostW.size() * sizeof(float);
    size_t sizeB = hostB.size() * sizeof(float);

    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&devW), sizeW, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&devB), sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&devO1), sizeO1, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&devO2), sizeO1, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&devTiling), sizeof(MmadTilingData), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(devW, sizeW, hostW.data(), sizeW, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(devB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));

    MmadTilingData tiling{};
    tiling.batch = batch;
    ACL_CHECK(
        aclrtMemcpy(devTiling, sizeof(MmadTilingData), &tiling, sizeof(MmadTilingData), ACL_MEMCPY_HOST_TO_DEVICE));

    FftMmadSelfTestLaunch(devW, devB, devO1, devO2, devTiling, stream);
    ACL_CHECK(aclrtSynchronizeStream(stream));

    std::vector<float> hostO1(sizeO1 / sizeof(float));
    std::vector<float> hostO2(sizeO1 / sizeof(float));
    ACL_CHECK(aclrtMemcpy(hostO1.data(), sizeO1, devO1, sizeO1, ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(hostO2.data(), sizeO1, devO2, sizeO1, ACL_MEMCPY_DEVICE_TO_HOST));
    if (!WriteBin(o1Path, hostO1) || !WriteBin(o2Path, hostO2)) {
        return 1;
    }
    std::cout << "  wrote " << o1Path << " (" << hostO1.size() << " floats)" << std::endl;
    std::cout << "  wrote " << o2Path << " (" << hostO2.size() << " floats)" << std::endl;

    ACL_CHECK(aclrtFree(devW));
    ACL_CHECK(aclrtFree(devB));
    ACL_CHECK(aclrtFree(devO1));
    ACL_CHECK(aclrtFree(devO2));
    ACL_CHECK(aclrtFree(devTiling));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
    return 0;
}
