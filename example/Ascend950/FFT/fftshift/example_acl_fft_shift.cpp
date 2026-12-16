/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <iostream>
#include <vector>
#include "asdsip.h"
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
using namespace AsdSip;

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

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，AscendCL初始化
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
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据复制到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// 示例全程持有的 ACL 资源, 失败早退与正常收尾统一经 ReleaseExampleResources 释放
struct ExampleAclResources {
    aclTensor* input = nullptr;
    aclTensor* out = nullptr;
    void* inputDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclrtStream stream = nullptr;
    int32_t deviceId = 0;
};

// 统一释放（issue #837）：任一失败早退分支与正常收尾共用, 仅释放实际已创建/分配的资源,
// 由 main 在唯一出口处调用一次, 避免中途失败泄漏 aclTensor 句柄、设备内存与 stream
void ReleaseExampleResources(const ExampleAclResources& res)
{
    if (res.input != nullptr) {
        aclDestroyTensor(res.input);
    }
    if (res.out != nullptr) {
        aclDestroyTensor(res.out);
    }
    if (res.inputDeviceAddr != nullptr) {
        aclrtFree(res.inputDeviceAddr);
    }
    if (res.outDeviceAddr != nullptr) {
        aclrtFree(res.outDeviceAddr);
    }
    if (res.stream != nullptr) {
        aclrtDestroyStream(res.stream);
    }
    aclrtResetDevice(res.deviceId);
    aclFinalize();
}

int main()
{
    int32_t deviceId = 0;
    // 优先从环境变量ASDSIP_DEVICE_ID 获取实际 device id(build.sh 由CI 映射卡注入), 未设置时默认 0
    const char* envDeviceId = std::getenv("ASDSIP_DEVICE_ID");
    if (envDeviceId != nullptr) {
        deviceId = std::atoi(envDeviceId);
    }
    ExampleAclResources res;
    res.deviceId = deviceId;
    auto ret = Init(deviceId, &res.stream);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 创造tensor的Host侧数据: batch 个 row x col 复数切片
    int64_t batch = 2, row = 4, col = 6;
    int64_t dist = 0; // 0 表示输入切片连续 (dist = row * col)
    const int64_t tensorSize = batch * row * col;
    std::vector<int64_t> inShape = {batch, row, col};
    std::vector<std::complex<float>> inputHostData(tensorSize, std::complex<float>(0, 0));
    for (int64_t i = 0; i < tensorSize; i++) {
        inputHostData[i] = std::complex<float>(static_cast<float>(i), static_cast<float>(i) + 1.0f);
    }
    std::vector<std::complex<float>> outHostData(tensorSize, std::complex<float>(0, 0));
    ret = CreateAclTensor(inputHostData, inShape, &res.inputDeviceAddr, aclDataType::ACL_COMPLEX64, &res.input);
    CHECK_RET(ret == ::ACL_SUCCESS, ReleaseExampleResources(res); return ret);
    ret = CreateAclTensor(outHostData, inShape, &res.outDeviceAddr, aclDataType::ACL_COMPLEX64, &res.out);
    CHECK_RET(ret == ::ACL_SUCCESS, ReleaseExampleResources(res); return ret);

    // 执行 FftShift: output[s][(r + (row+1)/2) % row][(c + (col+1)/2) % col] = input[s][r][c]
    const AspbStatus shiftStatus = asdFftShift(row, col, batch, dist, res.input, res.out, res.stream);
    if (shiftStatus != AsdSip::ErrorType::ACL_SUCCESS) {
        std::cout << "Execute failed." << std::endl;
        ReleaseExampleResources(res);
        return -1;
    }
    ret = aclrtSynchronizeStream(res.stream);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              ReleaseExampleResources(res); return ret);

    std::vector<std::complex<float>> outData(tensorSize, std::complex<float>(0, 0));
    ret = aclrtMemcpy(outData.data(), tensorSize * sizeof(outData[0]), res.outDeviceAddr,
                      tensorSize * sizeof(outData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); ReleaseExampleResources(res);
              return ret);

    // Host侧golden: 纯排列算子, 逐元素二进制比对
    const int64_t shiftR = (row + 1) / 2;
    const int64_t shiftC = (col + 1) / 2;
    int64_t diff = 0;
    for (int64_t s = 0; s < batch; s++) {
        for (int64_t r = 0; r < row; r++) {
            for (int64_t c = 0; c < col; c++) {
                auto expect = inputHostData[s * row * col + r * col + c];
                auto got = outData[s * row * col + (r + shiftR) % row * col + (c + shiftC) % col];
                if (expect != got) {
                    diff++;
                }
            }
        }
    }
    std::cout << "FftShift result: " << (diff == 0 ? "PASS" : "FAIL") << " (" << tensorSize - diff << "/" << tensorSize
              << " elements exact)" << std::endl;
    // 打印输出tensor值中前8个
    for (int64_t i = 0; i < 8; i++) {
        std::cout << outData[i] << "\t";
    }
    std::cout << "\nend result" << std::endl;
    std::cout << "Execute successfully." << std::endl;

    ReleaseExampleResources(res);
    // 精度自检结果必须经退出码传播（纯排列算子要求逐元素精确一致），避免 CI 假绿
    return diff == 0 ? 0 : 1;
}
