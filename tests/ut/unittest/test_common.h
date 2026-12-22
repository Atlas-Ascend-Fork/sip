/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_UNIT_TEST_COMMON_H
#define ASCEND_UNIT_TEST_COMMON_H

#include <sys/stat.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "mki/utils/SVector/SVector.h"

int64_t Prod(const Mki::SVector<int64_t>& vec);

/**
 * @brief 读取 golden 二进制文件（纯数据，无 header）并按 isclose(rtol, atol) 语义
 *        与 NPU 输出 host 数据直接比对，等价于原 compare_data.py 的 numpy 流程。
 *        消除每用例一次 python3 进程启动开销（gen_data.py 精度基准不变，golden
 *        仍由 python 侧预生成，见各 FFT 数据目录）。
 * @param goldenPath golden 文件路径（np.complex64/float32 纯数据 dump）
 * @param outHost    NPU 输出 host 内存首地址
 * @param outElems   NPU 输出元素个数
 * @param isComplex  true=complex64（元素 8 字节），false=float32（元素 4 字节）
 * @param rtol/atol  numpy.isclose 同名参数语义
 * @param maxAbsErr/maxRelErr 输出误差统计（可传 nullptr 忽略）
 * @return 0=全部在容差内；-1=文件读取失败；>0=超差元素个数
 */
static inline int CompareGoldenWithOutput(const std::string& goldenPath, const void* outHost, size_t outElems,
                                          bool isComplex, double rtol, double atol, double* maxAbsErr,
                                          double* maxRelErr)
{
    std::ifstream file(goldenPath, std::ios::binary);
    if (!file.is_open()) {
        std::cout << "CompareGoldenWithOutput: open golden failed: " << goldenPath << std::endl;
        return -1;
    }
    file.seekg(0, std::ios::end);
    std::streamoff byteSize = file.tellg();
    file.seekg(0, std::ios::beg);
    const size_t elemSize = isComplex ? sizeof(std::complex<float>) : sizeof(float);
    // 拒绝非整元素长度的 golden：完整正确前缀+残缺尾部的损坏文件不应作为有效参考
    if (byteSize < 0 || static_cast<size_t>(byteSize) % elemSize != 0) {
        std::cout << "CompareGoldenWithOutput: invalid golden file size (bytes=" << byteSize
                  << ", elemSize=" << elemSize << "): trailing bytes do not form a whole element" << std::endl;
        return -1;
    }
    size_t goldenElems = static_cast<size_t>(byteSize) / elemSize;
    if (goldenElems != outElems) {
        std::cout << "CompareGoldenWithOutput: size mismatch (out=" << outElems << ", gold=" << goldenElems << ")"
                  << std::endl;
        return -1;
    }

    // 一次性读入 golden 缓冲（避免逐元素 iostream 调用开销）
    std::vector<char> goldenBuf(static_cast<size_t>(byteSize));
    file.read(goldenBuf.data(), byteSize);
    // 读取不完整视为读取失败，零初始化缓冲不参与数值比较
    if (file.fail() || file.gcount() != byteSize) {
        std::cout << "CompareGoldenWithOutput: read golden failed: " << goldenPath << std::endl;
        return -1;
    }
    file.close();

    int mismatch = 0;
    double localMaxAbs = 0.0, localMaxRel = 0.0;
    for (size_t i = 0; i < outElems; ++i) {
        std::complex<double> o, g;
        if (isComplex) {
            // golden 与输出均为 planar 复数（实部虚部各 4 字节连续）
            const float* goldPtr = reinterpret_cast<const float*>(goldenBuf.data()) + i * 2;
            g = std::complex<double>(goldPtr[0], goldPtr[1]);
            const float* outPtr = reinterpret_cast<const float*>(outHost) + i * 2;
            o = std::complex<double>(outPtr[0], outPtr[1]);
        } else {
            g = static_cast<double>(reinterpret_cast<const float*>(goldenBuf.data())[i]);
            o = static_cast<double>(reinterpret_cast<const float*>(outHost)[i]);
        }
        double diff = std::abs(o - g);
        double tol = atol + rtol * std::abs(g);
        // NaN 安全：diff 为 NaN 时 (diff > tol) 恒 false 会漏检，用 !(diff <= tol)
        // 使 NaN 自然落入 mismatch 分支（对齐 numpy.isclose equal_nan=False 语义）
        if (!(diff <= tol)) {
            if (mismatch < 5) {
                std::cout << "  mismatch idx=" << i << " out=" << o << " gold=" << g << " diff=" << diff
                          << " tol=" << tol << std::endl;
            }
            ++mismatch;
        }
        if (diff > localMaxAbs) {
            localMaxAbs = diff;
        }
        double rel = diff / (std::abs(g) + 1e-10);
        if (rel > localMaxRel) {
            localMaxRel = rel;
        }
    }
    if (maxAbsErr != nullptr) {
        *maxAbsErr = localMaxAbs;
    }
    if (maxRelErr != nullptr) {
        *maxRelErr = localMaxRel;
    }
    return mismatch;
}

/**
 * @brief 对字符串进行 shell 单引号包裹，防止路径中的空格或特殊字符导致 system() 调用解析失败。
 * @param s 原始字符串（如文件路径）
 * @return 被单引号包裹并转义内部单引号的字符串
 */
static inline std::string ShellQuote(const std::string& s)
{
    std::string result = "'";
    for (char c : s) {
        if (c == '\'') {
            result += "'\\''";
        } else {
            result += c;
        }
    }
    result += "'";
    return result;
}

/**
 * @brief 判断路径是否存在。CI presmoke 作业使用 devtoolset-7（GCC 7.3），其标准库
 *        不提供 <filesystem>（GCC 8 起才有），因此统一用 POSIX stat 探测，
 *        语义等价 std::filesystem::exists，且不引入额外链接依赖。
 */
static inline bool PathExists(const std::string& path)
{
    struct stat info {};
    return !path.empty() && stat(path.c_str(), &info) == 0;
}

/**
 * @brief suite 级一次性的数据目录准备：按目标目录 key 记忆化，每个 key 仅执行一次
 *        mkdir/cp/chmod，消除原实现每用例 3 次 system() 的 fork 开销。
 *        调用方应以 static local 形式持有返回值（C++11 初始化 once 语义）。
 *        注意：函数级 static 非线程安全，仅限 gtest 串行执行场景使用。
 * @return 目标目录路径（不含结尾 data 子目录名，数据子目录为 destPath/dataDirName）
 */
static inline std::string PrepareDataDirOnce(const std::string& currentDir, const std::string& relUnderTests,
                                             const std::string& dataDirName)
{
    std::string originPath = currentDir + "/tests/ut/unittest/" + relUnderTests + "/" + dataDirName;
    std::string destPath = currentDir + "/build/tests/ut/unittest/" + relUnderTests;
    // UT 分片并行（build.sh --ut 按 GTEST_TOTAL_SHARDS/GTEST_SHARD_INDEX 分片）时，
    // 各分片为独立进程，会在运行期向数据目录写入 input/golden（SaveTensorToBin /
    // gen_data_*.py）。共享目录会互踩产物导致假失败，按分片隔离目录：
    // 单进程运行（未设置分片环境变量）路径不变，完全兼容
    const char* totalShards = std::getenv("GTEST_TOTAL_SHARDS");
    const char* shardIndex = std::getenv("GTEST_SHARD_INDEX");
    if (totalShards != nullptr && shardIndex != nullptr) {
        destPath += "/shard_" + std::string(shardIndex);
    }
    static std::set<std::string> doneKeys;
    if (doneKeys.count(destPath) != 0) {
        return destPath;
    }
    std::string cmd = "mkdir -p " + ShellQuote(destPath) + " && cp -rf " + ShellQuote(originPath) + " " +
                      ShellQuote(destPath) + " && chmod -R 755 " + ShellQuote(destPath + "/" + dataDirName + "/");
    // 数据准备失败必须可见：静默失败会残留旧 golden 造成假阳性比对（issue #417）。
    // 失败时不记忆化且返回空路径：调用方拼接的数据目录必然不存在，golden 生成/读取
    // 或调用方 exists() 断言会硬失败，避免失败仅停留 stderr、被用例结果静默吞掉
    int prepRc = system(cmd.c_str());
    if (prepRc != 0) {
        std::cerr << "PrepareDataDirOnce: data prep command failed (rc=" << prepRc << "): " << cmd << std::endl;
        return std::string();
    }
    doneKeys.insert(destPath);
    return destPath;
}

#endif // ASCEND_UNIT_TEST_COMMON_H
