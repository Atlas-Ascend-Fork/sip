/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASDOPS_UTIL_H
#define ASDOPS_UTIL_H

#include <array>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <complex>

#include "utils/op_desc.h"
#include "mki/operation.h"
#include "mki/utils/any/any.h"
#include "mki/utils/SVector/SVector.h"
#include "mki/utils/fp16/fp16_t.h"
#include <fstream>
#include <iterator>
#include <securec.h>
#include <sstream>
#include <iostream>
#include <stdexcept>

#include "ops.h"
#include "mki/utils/rt/rt.h"
#include "log/log.h"
#include "float_util.h"
#include "utils/assert.h"
#include "utils/aspb_status.h"
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include <unordered_map>

using namespace AsdSip;
using namespace Mki;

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

namespace AsdSip {

constexpr float FLOAT_MIN = -300;
constexpr float FLOAT_MAX = 300;

static std::runtime_error MakeRuntimeError(const std::string& message)
{
    ASDSIP_LOG(ERROR) << message;
    return std::runtime_error(message);
}

struct TensorContext {
    OpDesc opDesc;
    SVector<Tensor> inTensors;
    SVector<Tensor> outTensors;
};

struct aclTensorContext {
    OpDesc opDesc;
    SVector<Tensor> inTensors;
    SVector<Tensor> outTensors;
    SVector<aclTensor*> aclInTensors;
    SVector<aclTensor*> aclOutTensors;
};

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

template <typename T>
static int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                           aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据复制到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    // memcpy 失败时释放已分配设备内存并置空，避免调用方拿到内容未初始化的设备指针（issue #599）
    if (ret != ::ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    // aclTensor 创建失败时释放设备内存并返回错误码，避免空指针以成功码向外传播（issue #599）
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed.\n");
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    return 0;
}

/**
 * @brief 获取测试实际使用的 deviceId: 优先读取环境变量 ASDSIP_DEVICE_ID
 *        (build.sh 按 CI 映射卡解析出的物理卡号注入, 值可能为列表如 "4,5", 取首个编号),
 *        未设置时沿用用例传入的默认值(0)。
 *        注: UT 进程启动时已剥离 ASCEND_RT_VISIBLE_DEVICES, 无可见性限制时物理卡号
 *        即进程内合法 id, 不依赖运行时对可见卡的重编号语义。
 */
static int OpTestGetDeviceId(int deviceId)
{
    const char* envDeviceId = std::getenv("ASDSIP_DEVICE_ID");
    if (envDeviceId == nullptr || envDeviceId[0] == '\0') {
        return deviceId;
    }
    return std::atoi(envDeviceId);
}

/**
 * @brief UT 用例间设备保持开关 (ASDSIP_UT_KEEP_DEVICE=1 时生效)。
 *        背景单用例 ~4s 中 ~3.2s 耗在 OpTestEnd 的设备复位上: MkiRtDeviceResetCurrent/
 *        aclrtResetDevice 触发 TsdClient hccp/computer 进程 Close 握手 (实测 2.5~3.8s),
 *        下一用例 OpTestInit 又重新 Open (再加 ~0.2s)。153 例累计浪费约 8 分钟。
 *        开启后用例结束仅销毁 stream/释放显存, 不复位设备; 全部用例结束后由
 *        custom_main.cpp 注册的 gtest 全局环境 (testing::Environment::TearDown,
 *        RUN_ALL_TESTS 返回前调用) 统一复位一次, 保证设备资源归还, 规避 atexit
 *        (G.FUU.04)。CI 加速用, 默认关闭保持原行为。
 */
static bool UtKeepDeviceEnabled()
{
    const char* keep = std::getenv("ASDSIP_UT_KEEP_DEVICE");
    return keep != nullptr && keep[0] == '1';
}

/* 设备保持模式下仍需在用例结束时复位设备的标记 (见 OpTestMarkResetOnEnd)。 */
static bool utResetOnEndMarked = false;

/**
 * @brief 供对显存页隔离敏感的用例 (dot 族: sdot/cdotu/cdotc, 唯一做 workspace
 *        跨核归约回读的算子族) 在 OpTestEnd 前显式调用, 请求该用例结束时不走
 *        设备保持而回退基线复位路径。背景: 基线的 aclrtResetDevice 每例销毁并
 *        重建显存池, 页隔离语义最强; CI 实测 (run#396) 设备保持模式下 cdotu/
 *        cdotc 偶发回读到未初始化 workspace 页 (输出 nan+infj, 本地 48+ 轮未
 *        复现的低概率时序问题), 对该族保留基线语义, 代价 3 例约 10s。
 *        注: 本文件以 #include 方式编入各测试 TU, 标记为 TU 内 static,
 *        gtest 串行执行用例, 无跨用例竞争。
 */
static void OpTestMarkResetOnEnd() { utResetOnEndMarked = true; }

/**
 * @brief 设置deviceid并创造stream.
 */
static MkiRtStream OpTestInit(int deviceId)
{
    deviceId = OpTestGetDeviceId(deviceId);
    ASDSIP_LOG(INFO) << "MkiRtDeviceSetCurrent " << deviceId;
    int ret = MkiRtDeviceSetCurrent(deviceId);
    if (ret != 0) {
        std::stringstream ss;
        ss << "MkiRtDeviceSetCurrent failed, deviceId: " << deviceId << ", ret: " << ret;
        throw MakeRuntimeError(ss.str());
    }

    MkiRtStream stream = nullptr;
    ASDSIP_LOG(INFO) << "MkiRtStreamCreate call";
    ret = MkiRtStreamCreate(&stream, 0);
    if (ret != 0 || stream == nullptr) {
        std::stringstream ss;
        ss << "MkiRtStreamCreate failed, ret: " << ret << ", stream: " << stream;
        throw MakeRuntimeError(ss.str());
    }
    return stream;
}

/**
 * @brief 设置deviceid并创造stream.
 */
static int OpTestAclInit(int deviceId, aclrtStream* stream)
{
    deviceId = OpTestGetDeviceId(deviceId);
    // auto ret = aclInit(nullptr);
    // CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    auto ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

/**
 * @brief 清空释放goldenContext_的tensor数据，并重置launchParam和runInfo。
 */
static void OpTestCleanup(TensorContext& tensorContext, MkiRtStream& stream)
{
    for (auto tensor : tensorContext.inTensors) {
        if (tensor.data) {
            MkiRtMemFreeDevice(tensor.data);
        }
        if (tensor.hostData) {
            free(tensor.hostData);
        }
    }
    tensorContext.inTensors.clear();

    for (auto tensor : tensorContext.outTensors) {
        if (tensor.data) {
            MkiRtMemFreeDevice(tensor.data);
        }
        if (tensor.hostData) {
            free(tensor.hostData);
        }
    }
    tensorContext.outTensors.clear();

    if (stream) {
        MkiRtStreamDestroy(stream);
    }
}

static void OpTestCleanup(aclTensorContext& tensorContext)
{
    for (auto tensor : tensorContext.inTensors) {
        if (tensor.data) {
            MkiRtMemFreeDevice(tensor.data);
        }
        if (tensor.hostData) {
            free(tensor.hostData);
        }
    }
    tensorContext.inTensors.clear();

    for (auto tensor : tensorContext.outTensors) {
        if (tensor.data) {
            MkiRtMemFreeDevice(tensor.data);
        }
        if (tensor.hostData) {
            free(tensor.hostData);
        }
    }
    tensorContext.outTensors.clear();
}

static void OpTestResetDeviceFull(int deviceId)
{
    deviceId = OpTestGetDeviceId(deviceId);
    LOG_PRINT("[OpTestEnd] baseline-equivalent full reset device %d\n", deviceId);
    int ret = MkiRtDeviceResetCurrent(deviceId);
    ASDSIP_LOG_IF(ret != 0, ERROR) << "MkiRtDeviceResetCurrent fail";
    // 基线(ASDSIP_UT_KEEP_DEVICE=0)语义是同时复位 Mki 层与 ACL 层: aclrtResetDevice 销毁
    // ACL 上下文并归还显存池, 下一用例重新分配时不再复用本用例释放的脏页。
    // 仅复位 Mki 层时 ACL 显存池跨用例保留, 页隔离并未恢复, strmm m>128 跨 tile
    // 用例仍会读到脏页 nan (CI 269 例 failures=1)。与 aclTensorContext 版对齐。
    ret = aclrtResetDevice(deviceId);
    ASDSIP_LOG_IF(ret != 0, ERROR) << "aclrtResetDevice fail";
}

/**
 * @brief 供对显存页隔离敏感的用例 (strmm 三角掩码 workspace 跨核传递等) 在
 *        OpTestInit 前显式调用: 强制在本用例开始前执行基线等价的双重复位,
 *        本用例内所有分配均来自全新 ACL 显存池, 不复用前序用例释放的页。
 *        设备保持模式下使用; 非保持模式下设备本来就是每例复位, 直接返回。
 */
static void OpTestResetBeforeCase(int deviceId)
{
    if (!UtKeepDeviceEnabled()) {
        return;
    }
    OpTestResetDeviceFull(deviceId);
}

static void OpTestEnd(int deviceId, TensorContext& tensorContext, MkiRtStream& stream)
{
    deviceId = OpTestGetDeviceId(deviceId);
    OpTestCleanup(tensorContext, stream);
    // dot 族跨核归约回读对显存页隔离敏感, 用例已标记时回退基线复位 (见 OpTestMarkResetOnEnd)
    if (UtKeepDeviceEnabled() && !utResetOnEndMarked) {
        return;
    }
    utResetOnEndMarked = false;
    OpTestResetDeviceFull(deviceId);
}

static void OpTestEnd(int deviceId, aclTensorContext& tensorContext, MkiRtStream& stream)
{
    deviceId = OpTestGetDeviceId(deviceId);
    OpTestCleanup(tensorContext);
    int ret = aclrtDestroyStream(stream);
    ASDSIP_LOG_IF(ret != 0, ERROR) << "aclrtDestroyStream fail";
    if (UtKeepDeviceEnabled() && !utResetOnEndMarked) {
        // 收窄跨用例在途写窗口: 设备级同步保证前序异步操作全部落盘
        ret = aclrtSynchronizeDevice();
        ASDSIP_LOG_IF(ret != 0, ERROR) << "aclrtSynchronizeDevice fail";
        return;
    }
    utResetOnEndMarked = false;
    LOG_PRINT("[OpTestEnd] dot-family fallback: aclrtResetDevice device %d\n", deviceId);
    ret = aclrtResetDevice(deviceId);
    ASDSIP_LOG_IF(ret != 0, ERROR) << "aclrtResetDevice fail";
}

// hostdata copy to device data
static Status OpTestHostTensor2DeviceTensor(Tensor& tensor)
{
    int st = MkiRtMemMallocDevice(&tensor.data, tensor.dataSize, MKIRT_MEM_DEFAULT);
    if (st != MKIRT_SUCCESS) {
        std::stringstream ss;
        ss << "Device malloc intensor failed, ret: " << st << ", dataSize: " << tensor.dataSize
           << ", dtype: " << tensor.desc.dtype << ", dims: " << tensor.desc.dims;
        ASDSIP_LOG(ERROR) << ss.str();
        return Status::FailStatus(-1, ss.str());
    }

    st = MkiRtMemCopy(tensor.data, tensor.dataSize, tensor.hostData, tensor.dataSize, MKIRT_MEMCOPY_HOST_TO_DEVICE);
    if (st != MKIRT_SUCCESS) {
        std::stringstream ss;
        ss << "Memcpy host to device failed, ret: " << st << ", dataSize: " << tensor.dataSize
           << ", dtype: " << tensor.desc.dtype << ", dims: " << tensor.desc.dims;
        ASDSIP_LOG(ERROR) << ss.str();
        return Status::FailStatus(-1, ss.str());
    }
    return Status::OkStatus();
}

// 随机张量种子基数（issue #306）：各张量按序号派生独立种子（2026 + tensorIdx），
// 同一用例内多个随机输入张量的数据序列互不相同（issue #876）
static constexpr uint32_t OP_TEST_RAND_SEED_BASE = 2026U;

// 按 dtype 逐元素的 LCG 填充（issue #876 拆分：OpTestCreateHostRandTensor 仅保留
// dtype 分发与分配，语义逐字等价——cast 归属与原分支逐一对应）
template <typename T>
static void OpTestFillHostRandData(T* tensorData, int64_t count, uint32_t& rngState, float lower, float upper)
{
    for (int64_t i = 0; i < count; i++) {
        tensorData[i] = static_cast<T>(ut_random::Uniform(rngState, lower, upper));
    }
}

static void OpTestFillHostRandComplex64(std::complex<float>* tensorData, int64_t count, uint32_t& rngState)
{
    for (int64_t i = 0; i < count; i++) {
        tensorData[i] = {ut_random::Uniform(rngState, FLOAT_MIN, FLOAT_MAX),
                         ut_random::Uniform(rngState, FLOAT_MIN, FLOAT_MAX)};
    }
}

/**
 * @brief 随机生成tensor的hostdata值
 * @param tensorDesc tensor描述信息
 * @param rngSeed LCG 初始种子，由调用方按张量序号从 OP_TEST_RAND_SEED_BASE 派生
 */
static Tensor OpTestCreateHostRandTensor(const TensorDesc& tensorDesc, uint32_t rngSeed)
{
    Tensor tensor;
    tensor.desc = tensorDesc;

    // 工具链无关 LCG（issue #306）：跨编译器数据一致，失败可复现
    uint32_t rngState = rngSeed;
    if (tensorDesc.dtype == TENSOR_DTYPE_FLOAT) {
        tensor.dataSize = tensor.Numel() * sizeof(float);
        tensor.hostData = malloc(tensor.dataSize);
        OpTestFillHostRandData(static_cast<float*>(tensor.hostData), tensor.Numel(), rngState, FLOAT_MIN, FLOAT_MAX);
    } else if (tensorDesc.dtype == TENSOR_DTYPE_COMPLEX64) {
        tensor.dataSize = tensor.Numel() * sizeof(float) * 2;
        tensor.hostData = malloc(tensor.dataSize);
        OpTestFillHostRandComplex64(static_cast<std::complex<float>*>(tensor.hostData), tensor.Numel(), rngState);
    } else if (tensorDesc.dtype == TENSOR_DTYPE_FLOAT16) {
        tensor.dataSize = tensor.Numel() * sizeof(fp16_t);
        tensor.hostData = malloc(tensor.dataSize);
        OpTestFillHostRandData(static_cast<fp16_t*>(tensor.hostData), tensor.Numel(), rngState, FLOAT_MIN, FLOAT_MAX);
        ASDSIP_LOG(INFO) << "create fp16 call!";
    } else if (tensorDesc.dtype == TENSOR_DTYPE_INT32) {
        tensor.dataSize = tensor.Numel() * sizeof(int32_t);
        tensor.hostData = malloc(tensor.dataSize);
        OpTestFillHostRandData(static_cast<int32_t*>(tensor.hostData), tensor.Numel(), rngState, FLOAT_MIN, FLOAT_MAX);
        ASDSIP_LOG(INFO) << "create int32 call!";
    } else if (tensorDesc.dtype == TENSOR_DTYPE_INT16) {
        tensor.dataSize = tensor.Numel() * sizeof(int16_t);
        tensor.hostData = malloc(tensor.dataSize);
        OpTestFillHostRandData(static_cast<int16_t*>(tensor.hostData), tensor.Numel(), rngState, FLOAT_MIN, FLOAT_MAX);
        ASDSIP_LOG(INFO) << "create int16 call!";
    } else if (tensorDesc.dtype == TENSOR_DTYPE_COMPLEX32) {
        tensor.dataSize = tensor.Numel() * sizeof(fp16_t) * 2;
        tensor.hostData = malloc(tensor.dataSize);
        OpTestFillHostRandData(static_cast<fp16_t*>(tensor.hostData), tensor.Numel() * 2, rngState, 0.0f, 1.0f);
    } else {
        std::stringstream ss;
        ss << "dtype not support in CreateHostRandTensor, dtype: " << tensorDesc.dtype << ", dims: " << tensorDesc.dims;
        throw MakeRuntimeError(ss.str());
    }

    if (tensor.dataSize > 0 && tensor.hostData == nullptr) {
        std::stringstream ss;
        ss << "Host malloc intensor failed, dataSize: " << tensor.dataSize << ", dtype: " << tensorDesc.dtype
           << ", dims: " << tensorDesc.dims;
        throw MakeRuntimeError(ss.str());
    }
    return tensor;
}

/**
 * @brief tesor的device侧值复制到host侧
 * @param tensor tensor
 */
static Status CopyDeviceTensorToHostTensor(Tensor& tensor)
{
    if (tensor.hostData == nullptr) {
        tensor.hostData = malloc(tensor.dataSize);
        if (tensor.hostData == nullptr) {
            return Status::FailStatus(-1, "Host malloc outtensor failed.");
        }
    }

    int st = MkiRtMemCopy(tensor.hostData, tensor.dataSize, tensor.data, tensor.dataSize, MKIRT_MEMCOPY_DEVICE_TO_HOST);
    if (st != MKIRT_SUCCESS) {
        ASDSIP_LOG(ERROR) << "MkiRtMemCopy";
        return Status::FailStatus(-1, "Memcpy outtensor device to host failed");
    }

    return Status::OkStatus();
}

// 辅助函数：根据dtype返回元素大小（字节）
inline size_t GetElementSize(TensorDType dtype)
{
    switch (dtype) {
        case TENSOR_DTYPE_FLOAT:
            return 4;
        case TENSOR_DTYPE_FLOAT16:
            return 2;
        case TENSOR_DTYPE_INT16:
            return 2;
        case TENSOR_DTYPE_INT32:
            return 4;
        case TENSOR_DTYPE_INT64:
            return 8;
        case TENSOR_DTYPE_COMPLEX64:
            return 8;
        case TENSOR_DTYPE_COMPLEX32:
            return 4; // 2 * float16 = 2 * 2 bytes
        case TENSOR_DTYPE_UINT8:
            return 1;
        // 添加其他需要的类型
        default:
            return 0; // 未知类型
    }
}

// 辅助函数：根据dtype返回元素类型字符串
inline std::string GetElementDtype(TensorDType dtype)
{
    switch (dtype) {
        case TENSOR_DTYPE_FLOAT:
            return "float";
        case TENSOR_DTYPE_FLOAT16:
            return "half";
        case TENSOR_DTYPE_INT16:
            return "int16";
        case TENSOR_DTYPE_INT32:
            return "int32";
        case TENSOR_DTYPE_INT64:
            return "int64";
        case TENSOR_DTYPE_COMPLEX64:
            return "complex64";
        case TENSOR_DTYPE_COMPLEX32:
            return "complex32";
        case TENSOR_DTYPE_UINT8:
            return "uint8";
        // 添加其他需要的类型
        default:
            return "unknown"; // 未知类型
    }
}

inline bool SaveTensorToBin(const Tensor& tensor, const std::string& filename)
{
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open())
        return false;

    // 1. 写入dtype (int32_t)
    int32_t dtype = static_cast<int32_t>(tensor.desc.dtype);
    file.write(reinterpret_cast<const char*>(&dtype), sizeof(dtype));

    // 2. 写入维度数量 (int32_t)
    int32_t dimCount = static_cast<int32_t>(tensor.desc.dims.size());
    file.write(reinterpret_cast<const char*>(&dimCount), sizeof(dimCount));

    // 3. 写入每个维度值 (int64_t)
    for (int64_t dim : tensor.desc.dims) {
        file.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    }

    // 4. 写入原始数据
    size_t elemSize = GetElementSize(tensor.desc.dtype);
    int64_t numElements = tensor.Numel();
    size_t dataByteSize = numElements * elemSize;

    if (tensor.hostData && dataByteSize > 0) {
        file.write(reinterpret_cast<const char*>(tensor.hostData), dataByteSize);
    }

    return !file.fail();
}

inline bool SaveOutTensorToBin(const Tensor& tensor, const std::string& filename)
{
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open())
        return false;

    // 4. 写入原始数据
    size_t elemSize = GetElementSize(tensor.desc.dtype);
    int64_t numElements = tensor.Numel();
    size_t dataByteSize = numElements * elemSize;

    if (tensor.hostData && dataByteSize > 0) {
        file.write(reinterpret_cast<const char*>(tensor.hostData), dataByteSize);
    }

    return !file.fail();
}

/**
 * @brief 根据tensor描述信息生成tensor
 * @param inTensorDescs tensors描述信息集
 * @param TensorContext 记录input和output的tensor的数据结构
 */
static Status OpTestMallocInTensors(const SVector<TensorDesc>& inTensorDescs, TensorContext& tensorContext)
{
    size_t tensorIdx = 0;
    for (auto tensorDesc : inTensorDescs) {
        Tensor tensor;
        tensor = OpTestCreateHostRandTensor(tensorDesc, OP_TEST_RAND_SEED_BASE + static_cast<uint32_t>(tensorIdx));
        Status status = OpTestHostTensor2DeviceTensor(tensor);
        if (!status.Ok()) {
            std::stringstream ss;
            ss << "OpTestMallocInTensors failed at input index " << tensorIdx << ": " << status.Message();
            if (tensor.data) {
                MkiRtMemFreeDevice(tensor.data);
            }
            if (tensor.hostData) {
                free(tensor.hostData);
            }
            for (auto createdTensor : tensorContext.inTensors) {
                if (createdTensor.data) {
                    MkiRtMemFreeDevice(createdTensor.data);
                }
                if (createdTensor.hostData) {
                    free(createdTensor.hostData);
                }
            }
            tensorContext.inTensors.clear();
            throw MakeRuntimeError(ss.str());
        }
        tensorContext.inTensors.push_back(tensor);
        ++tensorIdx;
    }
    return Status::OkStatus();
}

static Status toAclTensorForUT(const Tensor& inTensor, aclTensor** outTensor, TensorDesc desc)
{
    SVector<int64_t> shape = desc.dims;

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *outTensor = aclCreateTensor(shape.data(), shape.size(), (aclDataType)inTensor.desc.dtype, strides.data(), 0,
                                 (aclFormat)inTensor.desc.format, shape.data(), shape.size(), inTensor.data);
    return Status::OkStatus();
}

static Status OpTestMallocInAclTensors(const SVector<TensorDesc>& inTensorDescs, aclTensorContext& tensorContext)
{
    size_t tensorIdx = 0;
    for (auto tensorDesc : inTensorDescs) {
        Tensor tensor;
        tensor = OpTestCreateHostRandTensor(tensorDesc, OP_TEST_RAND_SEED_BASE + static_cast<uint32_t>(tensorIdx));
        Status status = OpTestHostTensor2DeviceTensor(tensor);
        if (!status.Ok()) {
            ASDSIP_LOG(ERROR) << status.Message();
            return Status::FailStatus(-1, status.Message());
        }

        aclTensor* curr = nullptr;
        toAclTensorForUT(tensor, &curr, tensorDesc);

        tensorContext.inTensors.push_back(tensor);
        tensorContext.aclInTensors.push_back(curr);
        ++tensorIdx;
    }
    return Status::OkStatus();
}

} // namespace AsdSip

#endif
