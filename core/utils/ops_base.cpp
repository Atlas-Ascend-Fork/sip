/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "utils/ops_base.h"
#include <memory>
#include <iostream>
#include "ops.h"
#include "mki/types.h"
#include "log/log.h"
#include "mki/utils/platform/platform_info.h"
#include "acl_meta.h"

using namespace Mki;
using namespace AsdSip;

static Status MallocOutTensor(LaunchParam& launchParam, const Operation* op, SVector<Tensor>& outTensorList)
{
    AsdSip::OpDesc opDesc;
    opDesc.specificParam = launchParam.GetParam();
    int64_t outTensorNum = op->GetOutputNum(launchParam.GetParam());
    if (outTensorList.size() == 0) {
        for (int64_t i = 0; i < outTensorNum; i++) {
            Tensor tensor;
            launchParam.AddOutTensor(tensor);
            outTensorList.push_back(tensor);
        }
    } else if (outTensorList.size() == static_cast<size_t>(outTensorNum)) {
        for (int64_t i = 0; i < outTensorNum; i++) {
            launchParam.AddOutTensor(outTensorList.at(i));
        }
    } else {
        return Status::FailStatus(-1, "outTensorList size is wrong.");
    }

    Status status = op->InferShape(launchParam);
    if (!status.Ok()) {
        return status;
    }

    // 记录哪些槽位持有调用方预置的设备内存（进入本函数时 data != nullptr）：
    // 回滚时只释放本次调用新分配的内存，避免误释放调用方预置指针（PR #218 检视 P2）
    SVector<bool> preexisting(static_cast<size_t>(outTensorNum), false);
    for (int64_t i = 0; i < outTensorNum; i++) {
        preexisting[static_cast<size_t>(i)] = launchParam.GetOutTensor(i).data != nullptr;
    }

    for (int64_t i = 0; i < outTensorNum; i++) {
        Tensor& tensor = launchParam.GetOutTensor(i);
        Tensor& outTensor = outTensorList.at(i);

        tensor.dataSize = static_cast<size_t>(tensor.Numel()) *
                          static_cast<size_t>(GetTensorElementSize(tensor.desc.dtype));

        outTensor.dataSize = tensor.dataSize;
        outTensor.desc = tensor.desc;
        if (tensor.data == nullptr) {
            int st = MkiRtMemMallocDevice(&tensor.data, tensor.dataSize, MKIRT_MEM_DEFAULT);
            if (st != MKIRT_SUCCESS) {
                // 中途回滚（issue #294）：仅释放本次调用新分配的 [0..i-1] 设备内存，
                // 避免长驻进程在反复失败路径上持续泄漏直至 OOM
                for (int64_t j = 0; j < i; j++) {
                    if (preexisting[static_cast<size_t>(j)]) {
                        continue; // 调用方预置内存，所有权归调用方，不释放
                    }
                    Tensor& prev = launchParam.GetOutTensor(j);
                    if (prev.data != nullptr) {
                        (void)MkiRtMemFreeDevice(prev.data);
                        prev.data = nullptr;
                        outTensorList.at(j).data = nullptr;
                    }
                }
                ASDSIP_LOG(ERROR) << "Device malloc outtensor failed at index " << i;
                return Status::FailStatus(-1, "Device malloc outtensor failed.");
            }
            outTensor.data = tensor.data;
        }
    }

    return Status::OkStatus();
}

static Status MallocAndSetWorkspace(const KernelInfo& kernelInfo, RunInfo& runInfo)
{
    size_t bufferSize = kernelInfo.GetTotalScratchSize();
    if (bufferSize == 0) {
        ASDSIP_LOG(INFO) << "no workspace";
        return Status::OkStatus();
    }
    uint8_t* deviceBuffer = nullptr;
    void* tempDevicePtr = nullptr;
    int ret = MkiRtMemMallocDevice(&tempDevicePtr, bufferSize, MKIRT_MEM_DEFAULT);
    if (ret != MKIRT_SUCCESS) {
        ASDSIP_LOG(ERROR) << "MkiRtMemMallocDevice fail, errCode:" << ret << ", errName:" << MkiRtErrorName(ret)
                          << "errDesc:" << MkiRtErrorDesc(ret);
        return Status::FailStatus(-1, "malloc Workspace memory fail");
    }
    deviceBuffer = static_cast<uint8_t*>(tempDevicePtr);
    runInfo.SetScratchDeviceAddr(deviceBuffer);
    return Status::OkStatus();
}

static Status FreeWorkspace(const KernelInfo& kernelInfo, RunInfo& runInfo)
{
    uint8_t* deviceBuffer = runInfo.GetScratchDeviceAddr();
    if (deviceBuffer == nullptr || kernelInfo.GetTotalScratchSize() == 0) {
        return Status::OkStatus();
    }

    runInfo.SetScratchDeviceAddr(nullptr);
    const int syncRet = MkiRtStreamSynchronize(runInfo.GetStream());
    if (syncRet != MKIRT_SUCCESS) {
        // The workspace may still be in use by work submitted to the caller's stream.
        ASDSIP_LOG(ERROR) << "Workspace stream synchronization failed; device workspace retained, error: " << syncRet;
        return Status::FailStatus(syncRet, "Workspace stream synchronization failed.");
    }
    const int freeRet = MkiRtMemFreeDevice(deviceBuffer);
    if (freeRet != MKIRT_SUCCESS) {
        ASDSIP_LOG(ERROR) << "Workspace device memory release failed, error: " << freeRet;
        return Status::FailStatus(freeRet, "Workspace device memory release failed.");
    }

    return Status::OkStatus();
}

static Status RunAsdOpsImpl(LaunchParam& launchParam, const AsdSip::OpDesc& opDesc, RunInfo& runInfo,
                            const SVector<Tensor>& inTensorList, SVector<Tensor>& outTensorList, uint8_t* workspace)
{
    Operation* op = AsdSip::Ops::Instance().GetOperationByName(opDesc.opName);
    if (op == nullptr) {
        return Status::FailStatus(-1, "Get operation failed.");
    }

    int64_t inTensorNum = op->GetInputNum(launchParam.GetParam());
    if (inTensorList.size() != static_cast<size_t>(inTensorNum)) {
        return Status::FailStatus(-1, "Check inTensorList size failed.");
    }

    Status statusInfo = MallocOutTensor(launchParam, op, outTensorList);
    if (!statusInfo.Ok()) {
        return statusInfo;
    }
    std::unique_ptr<Kernel> kernel = static_cast<std::unique_ptr<Kernel>>(op->GetBestKernel(launchParam));
    if (kernel == nullptr) {
        return Status::FailStatus(-1, "Get best kernel failed.");
    }
    kernel->SetLaunchWithTiling(true);
    // Init 状态检查（issue #288，对齐 fft_c2c_regbase.cpp:87 既有写法）：
    // tiling 失败被吞后仍以未完成 tiling 启动内核，真实失败原因被掩盖
    auto initStatus = kernel->Init(launchParam);
    if (!initStatus.Ok()) {
        ASDSIP_LOG(ERROR) << "Kernel Init failed in RunAsdOpsImpl.";
        return initStatus;
    }

    if (workspace == nullptr) {
        const KernelInfo& kernelInfo = kernel->GetKernelInfo();
        statusInfo = MallocAndSetWorkspace(kernelInfo, runInfo);
        if (!statusInfo.Ok()) {
            return statusInfo;
        }
    } else {
        runInfo.SetScratchDeviceAddr(workspace);
    }

    ASDSIP_LOG(DEBUG) << kernel->GetName() << " run start, LaunchParam:\n" << launchParam.ToString();
    ASDSIP_LOG(DEBUG) << "RunInfo:\n" << runInfo.ToString();
    statusInfo = kernel->Run(launchParam, runInfo);

    ASDSIP_LOG_IF(!statusInfo.Ok(), ERROR) << kernel->GetName() << " run fail, error:" << statusInfo.ToString();
    if (!statusInfo.Ok()) {
        if (workspace == nullptr) {
            (void)FreeWorkspace(kernel->GetKernelInfo(), runInfo);
        }
        return statusInfo;
    }

    if (workspace == nullptr) {
        statusInfo = FreeWorkspace(kernel->GetKernelInfo(), runInfo);
        if (!statusInfo.Ok()) {
            return statusInfo;
        }
    }

    return statusInfo;
}

Status RunAsdOps(MkiRtStream stream, const AsdSip::OpDesc& opDesc, const SVector<Tensor>& inTensorList,
                 SVector<Tensor>& outTensorList, uint8_t* workspace)
{
    if (stream == nullptr) {
        ASDSIP_LOG(ERROR) << "stream is nullptr!";
        return Status::FailStatus(-1, "stream is nullptr!");
    }
    RunInfo runInfo;
    runInfo.SetStream(stream);
    LaunchParam launchParam;
    launchParam.SetParam(opDesc.specificParam);

    for (size_t i = 0; i < inTensorList.size(); i++) {
        launchParam.AddInTensor(inTensorList.at(i));
    }

    Status status = RunAsdOpsImpl(launchParam, opDesc, runInfo, inTensorList, outTensorList, workspace);
    if (!status.Ok()) {
        return status;
    }

    return Status::OkStatus();
}

Status MallocTensorInDevice(Tensor& tensor)
{
    int st = MkiRtMemMallocDevice(&tensor.data, tensor.dataSize, MKIRT_MEM_DEFAULT);
    if (st != MKIRT_SUCCESS) {
        ASDSIP_LOG(ERROR) << "Device malloc intensor failed.";
        return Status::FailStatus(-1, "Device malloc intensor failed.");
    }

    st = MkiRtMemCopy(tensor.data, tensor.dataSize, tensor.hostData, tensor.dataSize, MKIRT_MEMCOPY_HOST_TO_DEVICE);
    if (st != MKIRT_SUCCESS) {
        // 拷贝失败释放已分配设备内存（issue #294），避免错误路径泄漏
        (void)MkiRtMemFreeDevice(tensor.data);
        tensor.data = nullptr;
        ASDSIP_LOG(ERROR) << "Memcpy host to device failed.";
        return Status::FailStatus(-1, "Memcpy host to device failed.");
    }

    return Status::OkStatus();
}

Status CopyOutTensorToHost(Tensor& tensor)
{
    const bool allocated = (tensor.hostData == nullptr);
    if (allocated) {
        tensor.hostData = malloc(tensor.dataSize);
        if (tensor.hostData == nullptr) {
            return Status::FailStatus(-1, "Host malloc outtensor failed.");
        }
    }

    int st = MkiRtMemCopy(tensor.hostData, tensor.dataSize, tensor.data, tensor.dataSize, MKIRT_MEMCOPY_DEVICE_TO_HOST);
    if (st != MKIRT_SUCCESS) {
        if (allocated) {
            free(tensor.hostData);
            tensor.hostData = nullptr;
        }
        ASDSIP_LOG(ERROR) << "MkiRtMemCopy";
        return Status::FailStatus(-1, "Memcpy outtensor device to host failed");
    }

    return Status::OkStatus();
}

Status FreeTensorInDevice(const Tensor& tensor)
{
    MkiRtMemFreeDevice(tensor.data);
    return Status::OkStatus();
}

static Status RunAsdOpsImplV2(LaunchParam& launchParam, const AsdSip::OpDesc& opDesc, RunInfo& runInfo,
                              uint8_t* workspace)
{
    Operation* op = AsdSip::Ops::Instance().GetOperationByName(opDesc.opName);
    if (op == nullptr) {
        return Status::FailStatus(-1, "Get operation failed.");
    }

    Status status = op->InferShape(launchParam);
    if (!status.Ok()) {
        return status;
    }
    std::unique_ptr<Kernel> kernel = static_cast<std::unique_ptr<Kernel>>(op->GetBestKernel(launchParam));
    if (kernel == nullptr) {
        return Status::FailStatus(-1, "Get best kernel failed.");
    }
    kernel->SetLaunchWithTiling(true);
    // Init 状态检查（issue #288，对齐 fft_c2c_regbase.cpp:87 既有写法）：
    // tiling 失败被吞后仍以未完成 tiling 启动内核，真实失败原因被掩盖
    auto initStatus = kernel->Init(launchParam);
    if (!initStatus.Ok()) {
        ASDSIP_LOG(ERROR) << "Kernel Init failed in RunAsdOpsImplV2.";
        return initStatus;
    }
    if (workspace == nullptr) {
        const KernelInfo& kernelInfo = kernel->GetKernelInfo();
        status = MallocAndSetWorkspace(kernelInfo, runInfo);
        if (!status.Ok()) {
            return status;
        }
    } else {
        runInfo.SetScratchDeviceAddr(workspace);
    }
    ASDSIP_LOG(INFO) << kernel->GetName() << " run start, LaunchParam:\n" << launchParam.ToString();
    ASDSIP_LOG(INFO) << "RunInfo:\n" << runInfo.ToString();
    status = kernel->Run(launchParam, runInfo);

    ASDSIP_LOG_IF(!status.Ok(), ERROR) << kernel->GetName() << " run fail, error:" << status.ToString();
    if (!status.Ok()) {
        if (workspace == nullptr) {
            (void)FreeWorkspace(kernel->GetKernelInfo(), runInfo);
        }
        return status;
    }

    if (workspace == nullptr) {
        status = FreeWorkspace(kernel->GetKernelInfo(), runInfo);
        if (!status.Ok()) {
            return status;
        }
    }

    return status;
}

Status RunAsdOpsV2(MkiRtStream stream, const AsdSip::OpDesc& opDesc, const SVector<aclTensor*>& inTensorList,
                   SVector<aclTensor*>& outTensorList, uint8_t* workspace)
{
    if (stream == nullptr) {
        ASDSIP_LOG(ERROR) << "stream is nullptr!";
        return Status::FailStatus(-1, "stream is nullptr!");
    }
    RunInfo runInfo;
    runInfo.SetStream(stream);
    LaunchParam launchParam;
    launchParam.SetParam(opDesc.specificParam);

    for (size_t i = 0; i < inTensorList.size(); i++) {
        launchParam.AddInTensor(inTensorList.at(i));
    }

    for (size_t i = 0; i < outTensorList.size(); i++) {
        launchParam.AddOutTensor(outTensorList.at(i));
    }
    Status status = RunAsdOpsImplV2(launchParam, opDesc, runInfo, workspace);
    if (!status.Ok()) {
        ASDSIP_LOG(ERROR) << "Execute RunAsdOpsImplV2 failed.";
        return status;
    }

    ASDSIP_LOG(INFO) << "Execute RunAsdOpsV2 success.";
    return Status::OkStatus();
}

Status RunAsdOpsV2(MkiRtStream stream, const LaunchParam& launch, uint8_t* workspace, Kernel& preparedKernel)
{
    if (stream == nullptr || preparedKernel.GetKernelInfo().GetTotalScratchSize() != 0) {
        return Status::FailStatus(ERROR_INVALID_VALUE, "Prepared kernel requires a stream and zero workspace");
    }
    RunInfo runInfo;
    runInfo.SetStream(stream);
    runInfo.SetScratchDeviceAddr(workspace);
    return preparedKernel.Run(launch, runInfo);
}

// #ifndef UNITTEST
// 默认连续 strides 推导与显式 stride 分支同口径（issue #886）：任一乘法或
// storage size 溢出 int64 时返回 false，避免负值 stride 的 aclTensor 静默下发
static bool DeriveContiguousStrides(const SVector<int64_t>& shape, std::vector<int64_t>& stride, int64_t offset)
{
    stride.assign(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        if (__builtin_mul_overflow(shape[i + 1], stride[i + 1], &stride[i])) {
            return false;
        }
    }
    int64_t storageSize = 0;
    if (!stride.empty() && (__builtin_mul_overflow(stride[0], shape[0], &storageSize) ||
                            __builtin_add_overflow(storageSize, offset, &storageSize))) {
        return false;
    }
    return true;
}

// stride 数量不足 shape 长度时按连续布局补齐：补齐段乘法溢出返回 false（issue #886）
static bool PadStridesToShape(const SVector<int64_t>& shape, std::vector<int64_t>& stride)
{
    size_t strideOriginalSize = stride.size();
    for (auto i = strideOriginalSize; i < shape.size(); i++) {
        stride.push_back(1);
    }
    for (auto i = shape.size() - 2; i >= strideOriginalSize; i--) {
        if (__builtin_mul_overflow(shape[i + 1], stride[i + 1], &stride[i])) {
            return false;
        }
    }
    return true;
}

static bool ComputeExplicitStorageSize(const SVector<int64_t>& shape, const std::vector<int64_t>& stride,
                                       int64_t offset, int64_t& storageSize)
{
    if (shape.empty() || stride.size() != shape.size() || offset < 0) {
        return false;
    }
    int64_t maxOffset = 0;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] < 0 || stride[i] < 0) {
            return false;
        }
        if (shape[i] == 0) {
            storageSize = offset;
            return true;
        }
        int64_t term = 0;
        if (__builtin_mul_overflow(stride[i], shape[i] - 1, &term) ||
            __builtin_add_overflow(maxOffset, term, &maxOffset)) {
            return false;
        }
    }
    return !__builtin_add_overflow(maxOffset, 1, &storageSize) &&
           !__builtin_add_overflow(storageSize, offset, &storageSize);
}

Status toAclTensor(const Tensor& inTensor, aclTensor*& outTensor, std::vector<int64_t> stride)
{
    SVector<int64_t> shape = inTensor.desc.dims;

    if (stride.size() == 0) {
        if (!DeriveContiguousStrides(shape, stride, inTensor.desc.offset)) {
            outTensor = nullptr;
            return Status::FailStatus(ERROR_INVALID_VALUE, "tensor storage size overflows int64");
        }
        outTensor = aclCreateTensor(shape.data(), shape.size(), static_cast<aclDataType>(inTensor.desc.dtype),
                                    stride.data(), inTensor.desc.offset, static_cast<aclFormat>(inTensor.desc.format),
                                    shape.data(), shape.size(), inTensor.data);
    } else {
        if (shape.empty()) {
            outTensor = nullptr;
            return Status::FailStatus(ERROR_INVALID_VALUE, "explicit stride requires non-empty tensor shape");
        }
        if (stride.size() < shape.size()) {
            ASDSIP_LOG(ERROR) << "tensor stride size is not equal shape size!"
                              << "expected stride size is [ " << shape.size() << " ],"
                              << "actually is [ " << stride.size() << " ].";
            if (!PadStridesToShape(shape, stride)) {
                outTensor = nullptr;
                return Status::FailStatus(ERROR_INVALID_VALUE, "tensor storage size overflows int64");
            }
        }
        int64_t storageSize = 0;
        if (!ComputeExplicitStorageSize(shape, stride, inTensor.desc.offset, storageSize)) {
            outTensor = nullptr;
            return Status::FailStatus(ERROR_INVALID_VALUE, "tensor storage size overflows int64");
        }
        std::vector<int64_t> storageShape{storageSize};
        outTensor = aclCreateTensor(shape.data(), shape.size(), static_cast<aclDataType>(inTensor.desc.dtype),
                                    stride.data(), inTensor.desc.offset, static_cast<aclFormat>(inTensor.desc.format),
                                    storageShape.data(), storageShape.size(), inTensor.data);
    }
    // 空指针检查（issue #292）：aclCreateTensor 参数非法或资源不足时返回 nullptr，
    // 原实现不判空仍返回成功，空指针经 AddOutTensor/ACL nnop 调用链继续传播，
    // 单个失败张量即可污染整个 launch 流程（本助手被 30 余处调用）
    if (outTensor == nullptr) {
        ASDSIP_LOG(ERROR) << "aclCreateTensor failed, out tensor is nullptr.";
        return Status::FailStatus(-1, "aclCreateTensor failed.");
    }
    return Status::OkStatus();
}
// #endif
