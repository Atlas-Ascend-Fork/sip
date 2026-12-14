/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <string>
#include <stdexcept>
#include <complex>
#include <numeric>
#include <iostream>
#include <mki/utils/SVector/SVector.h>
#include "utils/assert.h"
#include "log/log.h"
#include "utils/fft_mode.h"
#include "base_inner_api.h"
#include "utils/ops_base.h"

#include "fftcore/fft_core_istft_any.h"

using namespace AsdSip;
using namespace Mki;

namespace {
constexpr size_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024; // unfold_grad 默认需求的框架workspace大小
constexpr int DIM_TWO = 2;
constexpr int DIM_SLICE = 1;
constexpr int64_t COMPLEX_CODE = 16;

// 小算子返回码检查：底层失败时抛出异常，由执行入口 asdFftExecIstftV2 的 try/catch
// 统一翻译为错误码，避免底层失败被静默吞掉后仍返回 ACL_SUCCESS（issue #194）
void CheckOpStatus(AspbStatus status, const char* opName)
{
    if (status != AsdSip::ErrorType::ACL_SUCCESS) {
        ASDSIP_LOG(ERROR) << "istft op " << opName << " failed.";
        throw std::runtime_error(std::string("istft op failed: ") + opName);
    }
}

struct UnfoldParams {
    const SVector<int64_t> sizes;
    const int64_t dim;
    const int64_t size;
    const int64_t step;
};

// 计算out expected signal len
// 前置约束：调用链位于 IstftParamsCheck 之后，center 已被强制 true、lengthOpt
// 已被强制 0（见 core/fft/istft.cpp 的检查改写），本函数仅承载 center=true 路径。
// 原 lengthOpt>0 与 center=false 两分支为不可达死代码，且 center=false 公式
// 有误（end-start+len 为 2 倍长度）；若后续放开 center=false/lengthOpt 支持，
// 需重新设计公式（本函数与 core/fft/istft.cpp 同款副本，两处必须同步修改）。
int64_t ComputerExpectedSliceSignalLen(struct IstftDesc& istftAnyParms)
{
    const int64_t nFft = istftAnyParms.nFft;
    const int64_t expectedOutputSignalLen = nFft + istftAnyParms.hopLengthOpt * (istftAnyParms.nFrames - 1);
    const int64_t start = nFft / 2;
    const int64_t end = -(nFft / 2);
    return end - start + expectedOutputSignalLen;
}

// 计算归一化系数
float IstftFftNormalizationScale(int64_t normalization, int64_t signal)
{
    auto norm = static_cast<FftNormMode>(normalization);
    if (norm == FftNormMode::NONE) {
        return 1.0f;
    }

    const float scaleDenom = (norm == FftNormMode::BY_ROOT_N) ? std::sqrt(signal) : static_cast<float>(signal);
    return 1.0f / scaleDenom;
}

// 规归一化
void IstftApplyNormalization(Tensor& out, int64_t normalization, int64_t signal, void* stream, uint8_t* deviceBuffer)
{
    auto scale = IstftFftNormalizationScale(normalization, signal);
    const float epsilon = 1e-6f;
    if (std::abs(scale - 1.0f) > epsilon) {
        CheckOpStatus(Muls(out, scale, out, stream, deviceBuffer), "Muls");
    }
}

AspbStatus Slice(Tensor& input, Tensor& out, int64_t dim, int64_t start, int64_t end, int64_t step, void* stream,
                 uint8_t* deviceBuffer)
{
    input.desc.dtype = Mki::TensorDType::TENSOR_DTYPE_FLOAT;
    SVector<int64_t> originalShape = input.desc.dims;
    input.desc.dims = {originalShape[0], originalShape[1] * 2};
    input.desc.strides[0] = input.desc.strides[0] * 2;

    out.desc.dtype = Mki::TensorDType::TENSOR_DTYPE_FLOAT;
    originalShape = out.desc.dims;
    out.desc.dims = {originalShape[0], originalShape[1] * 2};

    // 计算新的的shape 和 strides
    Mki::SVector<int64_t> inputDims = input.desc.dims;

    Mki::SVector<int64_t> tmpDims(input.desc.dims.size(), 0);
    for (size_t i = 0; i < tmpDims.size(); i++) {
        tmpDims[i] = inputDims[i];
    }

    int64_t dim_value = (end - start) / step;
    if ((end - start) % step != 0) {
        dim_value++;
    }

    tmpDims[dim] = dim_value * 2;

    std::vector<int64_t> tmpStrides = input.desc.strides;
    SVector<int64_t> strides(tmpStrides.size(), 1);
    for (size_t i = 0; i < tmpStrides.size(); i++) {
        strides[i] = tmpStrides[i] * step;
    }

    return AsStrided(input, out, tmpDims, strides, stream, start * strides[dim] * 2, deviceBuffer);
}

AspbStatus Expand(Tensor& input, Tensor& out, int64_t expandDim, int64_t expandDimValue, void* stream,
                  uint8_t* deviceBuffer)
{
    SVector<int64_t> shape = input.desc.dims;
    std::vector<int64_t> strides = input.desc.strides;
    SVector<int64_t> expandStrides(strides.size(), 0);
    SVector<int64_t> expandShape(shape.size(), 0);

    if (expandDim < 0 || static_cast<size_t>(expandDim) >= shape.size() || shape[expandDim] != 1) {
        ASDSIP_LOG(ERROR) << "invalid param! Expanded original dim should be 1.";
        return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM;
    }

    // stirdeds
    for (size_t i = 0; i < strides.size(); i++) {
        expandStrides[i] = strides[i];
    }
    expandStrides[expandDim] = 0;

    // shape
    for (size_t i = 0; i < shape.size(); i++) {
        expandShape[i] = shape[i];
    }
    expandShape[expandDim] = expandDimValue;

    return AsStrided(input, out, expandShape, expandStrides, stream, 0, deviceBuffer);
}

void GetRealAndImagTensor(Tensor& complexTensor, Tensor& realTensor, Tensor& imagTensor, void* stream,
                          uint8_t* deviceBuffer)
{
    SVector<int64_t> originalShape = complexTensor.desc.dims;
    std::vector<int64_t> originalStrides = complexTensor.desc.strides;

    // view_as_real 形状 [..., 2]
    complexTensor.desc.dtype = Mki::TensorDType::TENSOR_DTYPE_FLOAT;
    complexTensor.desc.dims.push_back(DIM_TWO);

    //  strides重新计算
    SVector<int64_t> realAndImagStrides(originalStrides.size(), 1);
    for (size_t i = 0; i < realAndImagStrides.size(); i++) {
        realAndImagStrides[i] = originalStrides[i] * 2;
    }

    realTensor.desc = {Mki::TensorDType::TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, originalShape, {}, 0};
    imagTensor.desc = {Mki::TensorDType::TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, originalShape, {}, 0};

    // 实部
    CheckOpStatus(AsStrided(complexTensor, realTensor, originalShape, realAndImagStrides, stream, 0, deviceBuffer),
                  "AsStrided");
    // 虚部
    CheckOpStatus(AsStrided(complexTensor, imagTensor, originalShape, realAndImagStrides, stream, 1, deviceBuffer),
                  "AsStrided");

    // view_as_complex
    complexTensor.desc.dtype = Mki::TensorDType::TENSOR_DTYPE_COMPLEX64;
    complexTensor.desc.dims.erase(complexTensor.desc.dims.end() - 1);
}

void ComplexTensor(Tensor& complexTensor, Tensor& realTensor, Tensor& imagTensor, void* stream, uint8_t* deviceBuffer)
{
    // view_as_real 形状 [..., 2]
    complexTensor.desc.dtype = Mki::TensorDType::TENSOR_DTYPE_FLOAT;
    complexTensor.desc.dims.push_back(DIM_TWO);

    CheckOpStatus(MakeComplex(realTensor, imagTensor, complexTensor, -1, stream, deviceBuffer), "MakeComplex");

    // view_as_complex
    complexTensor.desc.dtype = Mki::TensorDType::TENSOR_DTYPE_COMPLEX64;
    complexTensor.desc.dims.erase(complexTensor.desc.dims.end() - 1);
}

void UnfoldBackwardCp64(Mki::Tensor& grad, Mki::Tensor& out, struct UnfoldParams unfoldParms, void*& stream,
                        uint8_t* tempCP64Buffer, uint8_t* deviceBuffer, uint8_t* unfoldGradBuffer)
{
    SVector<int64_t> dims = unfoldParms.sizes;
    int64_t dim = unfoldParms.dim;
    int64_t size = unfoldParms.size;
    int64_t step = unfoldParms.step;
    SVector<int64_t> originalShape = grad.desc.dims;
    SVector<int64_t> outShape = out.desc.dims;

    Tensor real;
    real.desc = {Mki::TensorDType::TENSOR_DTYPE_FLOAT,
                 TENSOR_FORMAT_ND,
                 originalShape,
                 {originalShape[1] * originalShape[2], originalShape[2], 1},
                 0};
    real.data = tempCP64Buffer;
    real.dataSize = grad.dataSize / 2;

    Tensor imag;
    imag.desc = {Mki::TensorDType::TENSOR_DTYPE_FLOAT,
                 TENSOR_FORMAT_ND,
                 originalShape,
                 {originalShape[1] * originalShape[2], originalShape[2], 1},
                 0};
    imag.data = tempCP64Buffer + grad.dataSize / 2;
    imag.dataSize = grad.dataSize / 2;

    Tensor realOut;
    realOut.desc = {Mki::TensorDType::TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, outShape, {dims[1], 1}, 0};
    realOut.data = tempCP64Buffer + grad.dataSize;
    realOut.dataSize = out.dataSize / 2;

    Tensor imagOut;
    imagOut.desc = {Mki::TensorDType::TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, outShape, {dims[1], 1}, 0};
    imagOut.data = tempCP64Buffer + grad.dataSize + out.dataSize / 2;
    imagOut.dataSize = out.dataSize / 2;

    // 虚实分离
    GetRealAndImagTensor(grad, real, imag, stream, deviceBuffer);
    // unfold
    CheckOpStatus(UnfoldGrad(real, realOut, dims, dim, size, step, stream, unfoldGradBuffer), "UnfoldGrad");
    CheckOpStatus(UnfoldGrad(imag, imagOut, dims, dim, size, step, stream, unfoldGradBuffer), "UnfoldGrad");
    // 虚实结合
    ComplexTensor(out, realOut, imagOut, stream, deviceBuffer);
}

size_t SliceWindowSize(struct IstftDesc istftAnyDesc)
{
    size_t dtypeSize = istftAnyDesc.windowDtype == COMPLEX_CODE ? sizeof(std::complex<float>) : sizeof(float);
    return static_cast<size_t>(ComputerExpectedSliceSignalLen(istftAnyDesc)) * dtypeSize;
}

class WorkspaceScopeGuard {
public:
    explicit WorkspaceScopeGuard(workspace::Workspace& ws) : ws_(ws) {}
    ~WorkspaceScopeGuard()
    {
        while (count_ > 0 && ws_.CanRecycle()) {
            ws_.recycleLast();
            --count_;
        }
    }
    uint8_t* Allocate(size_t bytes)
    {
        uint8_t* ptr = static_cast<uint8_t*>(ws_.allocate(bytes));
        ++count_;
        return ptr;
    }

private:
    workspace::Workspace& ws_;
    size_t count_ = 0;
};

int64_t ComputeIstftSliceEnd(const IstftDesc& desc, int64_t start, int64_t expectedOutputSignalLen)
{
    int64_t end = expectedOutputSignalLen;
    if (desc.lengthOpt > 0) {
        end = start + desc.lengthOpt;
    } else if (desc.center) {
        end = -(desc.nFft / 2);
    }
    return (end < 0) ? (end + expectedOutputSignalLen) : end;
}

struct WindowEnvelopBuffers {
    uint8_t* windowSlice;
    uint8_t* windowExpand;
    uint8_t* tempCP64;
    uint8_t* device;
    uint8_t* unfoldGrad;
};

void ComputeWindowEnvelop(Tensor& window, Tensor& windowEnvelop, const IstftDesc& desc, int64_t expectedLen,
                          void* stream, const WindowEnvelopBuffers& bufs)
{
    int64_t nFft = desc.nFft;
    int64_t nFrames = desc.nFrames;
    size_t elemSize = GetTensorElementSize(window.desc.dtype);
    Tensor windowSq = window;
    windowSq.data = bufs.windowSlice;
    windowSq.dataSize = static_cast<size_t>(nFft) * elemSize;
    CheckOpStatus(Mul(window, window, windowSq, stream, bufs.device), "Mul");

    Tensor expandWin;
    expandWin.desc = {
        window.desc.dtype, Mki::TensorFormat::TENSOR_FORMAT_ND, {1, nFrames, nFft}, {nFrames * nFft, nFft, 1}, 0};
    expandWin.dataSize = static_cast<size_t>(nFrames) * static_cast<size_t>(nFft) * elemSize;
    expandWin.data = bufs.windowExpand;
    CheckOpStatus(Expand(windowSq, expandWin, 1, nFrames, stream, bufs.device), "Expand");

    windowEnvelop.desc = {
        window.desc.dtype, Mki::TensorFormat::TENSOR_FORMAT_ND, {1, expectedLen}, {expectedLen, 1}, 0};
    windowEnvelop.dataSize = static_cast<size_t>(expectedLen) * elemSize;

    struct UnfoldParams unfoldParmsCp64 = {{1, expectedLen}, 1, nFft, desc.hopLengthOpt};
    if (window.desc.dtype == Mki::TensorDType::TENSOR_DTYPE_FLOAT) {
        CheckOpStatus(
            UnfoldGrad(expandWin, windowEnvelop, {1, expectedLen}, 1, nFft, desc.hopLengthOpt, stream, bufs.unfoldGrad),
            "UnfoldGrad");
    } else {
        UnfoldBackwardCp64(expandWin, windowEnvelop, unfoldParmsCp64, stream, bufs.tempCP64, bufs.device,
                           bufs.unfoldGrad);
    }
}
} // namespace

size_t FFTCoreIstftAny::ComputerUnfoldBufferSize()
{
    const size_t expectedOutputSignalLen = static_cast<size_t>(istftAnyDesc.nFft +
                                                               istftAnyDesc.hopLengthOpt * (istftAnyDesc.nFrames - 1));
    return static_cast<size_t>(istftAnyDesc.channel) * expectedOutputSignalLen * sizeof(float) + SYS_WORKSPACE_SIZE;
}

size_t FFTCoreIstftAny::WindowExpandSize()
{
    size_t dtypeSize = istftAnyDesc.windowDtype == COMPLEX_CODE ? sizeof(std::complex<float>) : sizeof(float);
    return static_cast<size_t>(istftAnyDesc.nFrames) * static_cast<size_t>(istftAnyDesc.nFft) * dtypeSize;
}

// 仅统计在用 slice 缓冲：从未被读写过的 y 向 slice 白分配已连同其尺寸申报一并删除（issue #206）
size_t FFTCoreIstftAny::SliceSize() { return SliceWindowSize(istftAnyDesc); }

size_t FFTCoreIstftAny::TempYSize()
{
    size_t dtypeSize = istftAnyDesc.returnComplex ? sizeof(std::complex<float>) : sizeof(float);
    size_t expectedLen = static_cast<size_t>(istftAnyDesc.nFft +
                                             istftAnyDesc.hopLengthOpt * (istftAnyDesc.nFrames - 1));
    return static_cast<size_t>(istftAnyDesc.channel) * expectedLen * dtypeSize;
}

size_t FFTCoreIstftAny::TempCp64Size()
{
    const size_t expectedOutputSignalLen = static_cast<size_t>(istftAnyDesc.nFft +
                                                               istftAnyDesc.hopLengthOpt * (istftAnyDesc.nFrames - 1));
    size_t realAndImagOutputBufferSize = static_cast<size_t>(istftAnyDesc.channel) * expectedOutputSignalLen *
                                         sizeof(float) * 2;
    size_t realAndImagInputBufferSize = static_cast<size_t>(istftAnyDesc.channel) *
                                        static_cast<size_t>(istftAnyDesc.nFft) *
                                        static_cast<size_t>(istftAnyDesc.nFrames) * sizeof(std::complex<float>);
    return istftAnyDesc.returnComplex ? getAlignedSize(realAndImagOutputBufferSize + realAndImagInputBufferSize) : 0;
}

size_t FFTCoreIstftAny::EstimateWorkspaceSize()
{
    // unfold buffer size + input shape size (虚实分离需要) + 小算子 + slice + expand + yTemp size
    size_t unfoldBufferSize = getAlignedSize(ComputerUnfoldBufferSize());
    size_t tempCp64BufferSize = TempCp64Size();
    size_t expandSize = WindowExpandSize();
    size_t sliceSize = SliceSize();

    return unfoldBufferSize + getAlignedSize(ASYNC_WORKSPACE_SIZE) + getAlignedSize(tempCp64BufferSize) +
           getAlignedSize(expandSize) + getAlignedSize(sliceSize) + getAlignedSize(TempYSize());
}

void FFTCoreIstftAny::Run(Tensor& input, Tensor& window, Tensor& output, void* stream, workspace::Workspace& workspace)
{
    // 参数准备
    int64_t nFft = istftAnyDesc.nFft;
    SVector<int64_t> inputShape = input.desc.dims; // size: (channel, n_frames, fft_size)
    int64_t nFrames = istftAnyDesc.nFrames;
    int64_t channel = istftAnyDesc.channel;
    int64_t hopLength = istftAnyDesc.hopLengthOpt;
    int64_t expectedOutputSignalLen = nFft + hopLength * (nFrames - 1);

    // buffer 准备（RAII 守卫确保 CheckOpStatus 抛异常时也能回收已分配 workspace）
    WorkspaceScopeGuard wsGuard(workspace);
    tempCP64Buffer = wsGuard.Allocate(TempCp64Size());
    deviceBuffer = wsGuard.Allocate(ASYNC_WORKSPACE_SIZE);
    unfoldGradBuffer = wsGuard.Allocate(ComputerUnfoldBufferSize());
    windowSliceBuffer = wsGuard.Allocate(SliceWindowSize(istftAnyDesc));
    windowExpandBuffer = wsGuard.Allocate(WindowExpandSize());
    tempYBuffer = wsGuard.Allocate(TempYSize());

    // sip fft 不支持 normalize, 需在这先ifft normalize 预处理
    FftNormMode norm = istftAnyDesc.normalized ? FftNormMode::BY_ROOT_N : FftNormMode::BY_N;
    int64_t normInt = static_cast<int64_t>(norm);
    IstftApplyNormalization(input, normInt, nFft, stream, deviceBuffer);

    Tensor yTemp = input; // size: (channel, n_frames, n_fft)yTemp

    // 窗口应用、重叠相加
    window.desc.dims = {1, 1, nFft};
    window.desc.strides = {nFft, nFft, 1};
    CheckOpStatus(Mul(input, window, yTemp, stream, deviceBuffer), "Mul"); // size: yTemp (channel, n_frames, nFft)
    yTemp.desc.strides = {nFrames * nFft, nFft, 1};

    Tensor y;
    TensorDType dtype = istftAnyDesc.returnComplex ? Mki::TensorDType::TENSOR_DTYPE_COMPLEX64 :
                                                     Mki::TensorDType::TENSOR_DTYPE_FLOAT;
    y.desc = {dtype,
              Mki::TensorFormat::TENSOR_FORMAT_ND,
              {channel, expectedOutputSignalLen},
              {expectedOutputSignalLen, 1},
              0};
    y.dataSize = static_cast<size_t>(channel) * static_cast<size_t>(expectedOutputSignalLen) *
                 GetTensorElementSize(dtype);
    y.data = tempYBuffer;

    struct UnfoldParams unfoldParms = {{inputShape[0], expectedOutputSignalLen}, 1, nFft, hopLength};
    if (!istftAnyDesc.returnComplex) {
        CheckOpStatus(UnfoldGrad(yTemp, y, {inputShape[0], expectedOutputSignalLen}, 1, nFft, hopLength, stream,
                                 unfoldGradBuffer),
                      "UnfoldGrad");
    } else {
        UnfoldBackwardCp64(yTemp, y, unfoldParms, stream, tempCP64Buffer, deviceBuffer, unfoldGradBuffer);
    }
    // 窗口包络计算：w^2 写入 workspace scratch，不回写用户 window 存储（避免同一 plan 重复执行时包络被平方）
    Tensor windowEnvelop;
    windowEnvelop.data = input.data;
    WindowEnvelopBuffers envBufs = {windowSliceBuffer, windowExpandBuffer, tempCP64Buffer, deviceBuffer,
                                    unfoldGradBuffer};
    ComputeWindowEnvelop(window, windowEnvelop, istftAnyDesc, expectedOutputSignalLen, stream, envBufs);

    // 中心裁剪和长度调整
    auto start = istftAnyDesc.center ? nFft / 2 : 0;
    auto end = ComputeIstftSliceEnd(istftAnyDesc, start, expectedOutputSignalLen);

    // 归一化
    CheckOpStatus(Div(y, windowEnvelop, y, stream, deviceBuffer), "Div");
    CheckOpStatus(Slice(y, output, DIM_SLICE, start, end, 1, stream, deviceBuffer), "Slice");

    ASDSIP_LOG(INFO) << "FFTCoreAny run success.";
}

// void * tensor to mki tensor
void FFTCoreIstftAny::Run(void* input, void* window, void* output, void* stream, workspace::Workspace& workspace)
{
    Tensor inTensor;
    Tensor outTensor;
    Tensor windowTensor;
    SVector<int64_t> inputShape = {istftAnyDesc.channel, istftAnyDesc.nFrames, istftAnyDesc.nFft};
    std::vector<int64_t> inputStrides = {istftAnyDesc.nFrames * istftAnyDesc.nFft, istftAnyDesc.nFrames, 1};
    std::vector<int64_t> outputStrides = {istftAnyDesc.outSignalLen, 1};
    SVector<int64_t> outShape = {istftAnyDesc.channel, istftAnyDesc.outSignalLen};
    TensorDType dtype = Mki::TensorDType::TENSOR_DTYPE_COMPLEX64;
    if (!istftAnyDesc.returnComplex) {
        dtype = Mki::TensorDType::TENSOR_DTYPE_FLOAT;
    }

    size_t dtypeSize = istftAnyDesc.returnComplex ? sizeof(std::complex<float>) : sizeof(float);
    inTensor.desc = {dtype, Mki::TensorFormat::TENSOR_FORMAT_ND, inputShape, inputStrides, 0};
    inTensor.data = input;
    inTensor.dataSize = dtypeSize * static_cast<size_t>(istftAnyDesc.nFrames) * static_cast<size_t>(istftAnyDesc.nFft) *
                        static_cast<size_t>(istftAnyDesc.channel);

    outTensor.desc = {dtype, Mki::TensorFormat::TENSOR_FORMAT_ND, outShape, outputStrides, 0};
    outTensor.data = output;
    outTensor.dataSize = dtypeSize * static_cast<size_t>(istftAnyDesc.channel) *
                         static_cast<size_t>(istftAnyDesc.outSignalLen);

    if (istftAnyDesc.windowDtype == COMPLEX_CODE) {
        dtype = Mki::TensorDType::TENSOR_DTYPE_COMPLEX64;
    } else {
        dtype = Mki::TensorDType::TENSOR_DTYPE_FLOAT;
    }
    dtypeSize = (dtype == Mki::TensorDType::TENSOR_DTYPE_COMPLEX64) ? sizeof(std::complex<float>) : sizeof(float);
    windowTensor.desc = {dtype, Mki::TensorFormat::TENSOR_FORMAT_ND, {istftAnyDesc.winLengthOpt}, {1}, 0};
    windowTensor.data = window;
    windowTensor.dataSize = static_cast<size_t>(istftAnyDesc.winLengthOpt) * dtypeSize;

    Run(inTensor, windowTensor, outTensor, stream, workspace);
}
