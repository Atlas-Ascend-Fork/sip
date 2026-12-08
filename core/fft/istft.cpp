/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include "utils/assert.h"
#include "utils/sip_lock.h"
#include "fftplan/fft_plan_cache.h"
#include "fft_api.h"
#include "fftcore/fft_core_istft_any.h"
#include "fftcore/ops_fft_kernel_stub.h"
#include "fftoperation/transpose.h"

namespace AsdSip {
using namespace Mki;
using namespace AsdSip;

constexpr int64_t ISTFTANY_CORE_STEP = 2;
constexpr int64_t ISTFT_K_FACTOR_2 = 2;
constexpr int64_t INPUT_SUPPORTED_DIM = 3;
constexpr int64_t OUTPUT_SUPPORTED_DIM = 2;
constexpr int64_t WINDOW_SUPPORTED_DIM = 1;
constexpr int64_t OUT_SIGNAL_LEN_DIM = 1;
constexpr int64_t N_FRAME_DIM = 2;
constexpr int64_t FFT_SIZE_DIM = 1;
constexpr int64_t CHANNEL_DIM = 0;
constexpr int64_t SUPPORTED_MAX_N_FFT = 1500;
constexpr int64_t SUPPORTED_MAX_HOP_LEN = 1500;

inline size_t IstftComputeWorkspaceSize(const AsdSip::FFTPlan& plan)
{
    size_t workspaceSize = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(plan.steps.size()); i++) {
        workspaceSize = std::max(workspaceSize, plan.steps[i].operation->EstimateWorkspaceSize());
    }

    return workspaceSize;
}

inline bool IstftShouldAllocTempCaches(const AsdSip::FFTPlan& plan) { return plan.steps.size() > 1; }

inline bool IstftShouldAllocWorkspace(const AsdSip::FFTPlan& plan) { return IstftComputeWorkspaceSize(plan) != 0; }

// workspace 绑定/需求量双重守卫（issue #162/#486，口径与 fft_api.cpp CheckWorkspaceBinding
// 一致）：绑定守卫要求需 workspace 的 plan 已 SetWorkspace（#162）；需求量守卫要求先经
// asdFftGetWorkspaceSize 记录需求量——plan.workspaceSize 为 0 时 Workspace 以
// capacity_==0"容量未知"语义构造，#195 的 allocate 越界防护被整体旁路
inline AspbStatus IstftCheckWorkspaceBinding(const AsdSip::FFTPlan& plan)
{
    const bool workspaceRequired = IstftShouldAllocTempCaches(plan) || IstftShouldAllocWorkspace(plan);
    if (workspaceRequired && !plan.hasWorkspace()) {
        ASDSIP_LOG(ERROR) << "workspace has not been allocated.";
        return AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }
    if (workspaceRequired && plan.workspaceSize == 0) {
        ASDSIP_LOG(ERROR) << "workspace size has not been queried, call asdFftGetWorkspaceSize before exec.";
        return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM;
    }
    return AsdSip::ErrorType::ACL_SUCCESS;
}

std::vector<void*> IstftAllocInterCaches(FFTPlan& plan, workspace::Workspace& wkspace)
{
    std::vector<void*> cache;
    int64_t num = plan.steps.size() <= ISTFT_K_FACTOR_2 ? 1 : ISTFT_K_FACTOR_2;
    for (int64_t i = 0; i < num; i++) {
        size_t dataSize = getAlignedSize(
            plan.eleNum() * GetTensorElementSize(Mki::TensorDType::TENSOR_DTYPE_COMPLEX64) + K_BLOCK_SIZE);
        cache.push_back(wkspace.allocate(dataSize));
    }
    return cache;
}

void IstftRecycleInterCaches(FFTPlan& plan, workspace::Workspace& wkspace)
{
    int64_t num = plan.steps.size() <= ISTFT_K_FACTOR_2 ? 1 : ISTFT_K_FACTOR_2;
    for (int64_t i = 0; i < num; i++) {
        // 容错回收（issue #486）：异常 catch 内清理时 allocate 可能部分完成后即抛出，
        // 此时无可回收项，直接 recycleLast 会在 catch 内二次抛异常穿透 C 接口
        if (wkspace.CanRecycle()) {
            wkspace.recycleLast();
        }
    }
}

void addIstftransposeStep(FFTPlan& plan, int axis0, int axis1, const SVector<int64_t>& dims)
{
    plan.steps.push_back(PlanStep{});
    PlanStep& step = plan.steps.back();
    step.operation = std::unique_ptr<FftOperation>(std::make_unique<Transpose>(axis0, axis1, dims));
}

// 获取istft的core
std::unique_ptr<FftOperation> getIstftCore(const struct IstftDesc& istftAnyParms, FFTPlan& plan)
{
    (void)plan;
    std::unique_ptr<FftOperation> unique(nullptr);
    unique.reset(new FFTCoreIstftAny(istftAnyParms));

    if (!unique->init()) {
        plan.markFailed();
        ASDSIP_LOG(ERROR) << "initialize istft fftcore failed.";
        throw std::runtime_error("initialize istft fftcore failed.");
    }

    return unique;
}

// 增加istft any step
void AddFFTIstftSteps(FFTPlan& plan, struct IstftDesc& istftAnyParms)
{
    plan.steps.push_back(PlanStep{getIstftCore(istftAnyParms, plan)});
}

void InitIstftSteps(FFTPlan& plan, struct IstftDesc& istftAnyParms)
{
    // 由于第一步是transpose, 但在MakePlan1DFft已经加了首个step, 需要调整一下step顺序。
    addIstftransposeStep(plan, FFT_SIZE_DIM, N_FRAME_DIM,
                         {istftAnyParms.channel, istftAnyParms.fftSize, istftAnyParms.nFrames});

    // c2c or c2r
    AddFFTIstftSteps(plan, istftAnyParms);

    // 根据计算逻辑，第一步是本应该transpose, 但在MakePlan1DFft已经加了首个step, 需要调整一下step顺序。
    std::swap(plan.steps[0], plan.steps[1]);

    plan.markInitialized();
}

// c2c 运行前参数校验
bool MatchIstftC2C(const FFTPlan& plan, const aclTensor* input)
{
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    auto ret = aclGetDataType(input, &dataType);
    if (ret != ::ACL_SUCCESS || dataType != aclDataType::ACL_COMPLEX64) {
        ASDSIP_LOG(ERROR) << "Invalid input or invalid input dtype! Only Support complex64!";
        return false;
    }

    int64_t* realInputDims = nullptr;
    uint64_t realDim = 0;
    ret = aclGetViewShape(input, &realInputDims, &realDim);
    if (ret != ::ACL_SUCCESS || realDim != INPUT_SUPPORTED_DIM) {
        if (realInputDims != nullptr) {
            delete[] realInputDims;
            realInputDims = nullptr;
        }
        ASDSIP_LOG(ERROR) << "Invalid input! Failed to get input shape!";
        return false;
    }

    int64_t channel = realInputDims[CHANNEL_DIM];
    int64_t fftSize = realInputDims[FFT_SIZE_DIM];
    int64_t nFrames = realInputDims[N_FRAME_DIM];

    delete[] realInputDims;
    realInputDims = nullptr;

    // 校验 俩次的input shape是否一样
    if (channel != plan.istftDesc.channel || fftSize != plan.istftDesc.fftSize || nFrames != plan.istftDesc.nFrames) {
        ASDSIP_LOG(ERROR) << "The input shape is not equal to the shape recorded by plan!";
        return false;
    }

    // avoid check for fft stride
    if (plan.fftStrides[0] != 1) {
        return true;
    }

    if (fftSize != plan.fftSizes[0]) {
        ASDSIP_LOG(ERROR) << "Invalid input shape!";
        return false;
    }
    return true;
}

AspbStatus asdFftExecIstftV2(FFTPlan& plan, const aclTensor* input, const aclTensor* window_opt,
                             const aclTensor* output)
{
    if (!plan.isInitialized()) {
        ASDSIP_LOG(ERROR) << "plan is not initialized.";
        return ErrorType::ACL_ERROR_INVALID_PARAM;
    }

    // workspace 绑定/需求量双重守卫（issue #162/#486），口径与 asdFftExecV2 一致
    AspbStatus wsGuardStatus = IstftCheckWorkspaceBinding(plan);
    if (wsGuardStatus != AsdSip::ErrorType::ACL_SUCCESS) {
        return wsGuardStatus;
    }

    // 带容量构造：allocate 越界即抛异常，防止用户传入小于需求量的 workspace 静默越界写（issue #195）
    workspace::Workspace wkspace(plan.workspaceAddr, plan.workspaceSize);
    wkspace.Reset();

    void* inputData = Mki::GetStorageAddr(input);
    if (inputData == nullptr) {
        ASDSIP_LOG(ERROR) << "input aclTensor data is nullptr.";
        return AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    void* windowData = Mki::GetStorageAddr(window_opt);
    if (windowData == nullptr) {
        ASDSIP_LOG(ERROR) << "window_opt aclTensor data is nullptr.";
        return AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    void* outputData = Mki::GetStorageAddr(output);
    if (outputData == nullptr) {
        ASDSIP_LOG(ERROR) << "output aclTensor data is nullptr.";
        return AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    AspbStatus interceptStatus = OpsFftBackendUnifyIntercept(plan);
    if (interceptStatus != ErrorType::ACL_SUCCESS) {
        return interceptStatus;
    }

    // 1 transpose transposeOut size: (channel, n_frames, fft_size)
    // 2 c2c or c2r size: (channel, n_frames, n_fft) c2c n_fft = fft_size; c2r n_fft = (fft_size - 1) * 2
    // 执行链异常防护：workspace 回收/对齐校验等抛出的异常不得穿透 extern "C" 边界（issue #193），
    // 口径与 asdFftExecV2 一致——异常时回收临时缓存并翻译为错误码；多步临时缓存分配
    // 纳入防护（issue #486）：用户绑定小容量 workspace 触发 allocate 越界时异常同样不得穿透
    try {
        std::vector<void*> tmpCache = IstftAllocInterCaches(plan, wkspace);
        int ping = 0;
        for (int64_t i = 0; i < static_cast<int64_t>(plan.steps.size()); i++) {
            void* tmpIn = i == 0 ? inputData : tmpCache[1 - ping];
            void* tmpOut = i == static_cast<int64_t>(plan.steps.size()) - 1 ? outputData : tmpCache[ping];

            if (i != ISTFTANY_CORE_STEP) {
                plan.steps[i].operation->Run(tmpIn, tmpOut, plan.stream, wkspace);
            } else {
                plan.steps[i].operation->Run(tmpIn, windowData, tmpOut, plan.stream, wkspace);
            }
            ping = 1 - ping;
        }
    } catch (const std::exception& e) {
        IstftRecycleInterCaches(plan, wkspace);
        ASDSIP_LOG(ERROR) << "asdFftExecIstft failed: " << e.what();
        return AsdSip::ErrorType::ACL_ERROR_INTERNAL_ERROR;
    }

    IstftRecycleInterCaches(plan, wkspace);

    return AsdSip::ErrorType::ACL_SUCCESS;
}

// 计算out expected signal len
// 前置约束：调用前 IstftParamsCheck 已无条件强制 center=true、lengthOpt=0
// （center=false/lengthOpt 非 0 均被改写并告警），本函数仅承载 center=true 路径。
// 原 lengthOpt>0 与 center=false 两分支为不可达死代码，且 center=false 公式
// 有误（end-start+len 为 2 倍长度）；若后续放开 center=false/lengthOpt 支持，
// 需重新设计公式（本函数在 core/fft/fftcore/fft_core_istft_any.cpp 有同款副本，
// 两处必须同步修改）。
int64_t ComputerExpectedSliceSignalLen(struct IstftDesc& istftAnyParms)
{
    const int64_t nFft = istftAnyParms.nFft;
    const int64_t expectedOutputSignalLen = nFft + istftAnyParms.hopLengthOpt * (istftAnyParms.nFrames - 1);
    const int64_t start = nFft / 2;
    const int64_t end = -(nFft / 2);
    return end - start + expectedOutputSignalLen;
}

bool IstftCheckShapeOverflow(const struct IstftDesc& istftAnyParms)
{
    const int64_t maxInt64 = std::numeric_limits<int64_t>::max();
    if (istftAnyParms.channel > maxInt64 / istftAnyParms.nFrames) {
        ASDSIP_LOG(ERROR) << "istft input channel * nFrames overflows int64_t.";
        return false;
    }
    if (istftAnyParms.nFrames - 1 > (maxInt64 - istftAnyParms.nFft) / istftAnyParms.hopLengthOpt) {
        ASDSIP_LOG(ERROR) << "istft expected output signal length overflows int64_t.";
        return false;
    }
    return true;
}

// istft params check
bool IstftParamsCheck(struct IstftDesc& istftAnyParms, const aclTensor* input)
{
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    auto ret = aclGetDataType(input, &dataType);
    if (ret != ::ACL_SUCCESS || dataType != aclDataType::ACL_COMPLEX64) {
        ASDSIP_LOG(ERROR) << "Invalid input or invalid input dtype! Only Support complex64!";
        return false;
    }

    int64_t* realInputDims = nullptr;
    uint64_t realDim = 0;
    ret = aclGetViewShape(input, &realInputDims, &realDim);
    if (ret != ::ACL_SUCCESS || realDim != INPUT_SUPPORTED_DIM) {
        if (realInputDims != nullptr) {
            delete[] realInputDims;
            realInputDims = nullptr;
        }
        ASDSIP_LOG(ERROR) << "Invalid input! Only 3-dimensional tensors are supported!";
        return false;
    }

    // record input shape
    auto nFrames = realInputDims[N_FRAME_DIM];
    auto fftSize = realInputDims[FFT_SIZE_DIM];
    auto channel = realInputDims[CHANNEL_DIM];
    istftAnyParms.channel = channel;
    istftAnyParms.nFrames = nFrames;
    istftAnyParms.fftSize = fftSize;

    delete[] realInputDims;
    realInputDims = nullptr;

    // center check
    if (!istftAnyParms.center) {
        istftAnyParms.center = true;
        ASDSIP_LOG(WARN) << "warning: Currently, the supported center is only true.";
    }

    // normalized check
    if (istftAnyParms.normalized) {
        istftAnyParms.normalized = false;
        ASDSIP_LOG(WARN) << "warning: Currently, the supported normalized is only false.";
    }

    // onesidedOpt check
    if (istftAnyParms.onesidedOpt) {
        istftAnyParms.onesidedOpt = false;
        ASDSIP_LOG(WARN) << "warning: Currently, the supported onesidedOpt is only false.";
    }

    // returnComplex check
    if (!istftAnyParms.returnComplex) {
        istftAnyParms.returnComplex = true;
        ASDSIP_LOG(WARN) << "warning: Currently, the supported returnComplex is only true.";
    }

    // channel check
    ASDSIP_CHECK(istftAnyParms.channel > 0, "Currently, the channel dim value of input should be more than 0",
                 return false);

    // frame check
    ASDSIP_CHECK(istftAnyParms.nFrames > 1, "Currently, the nFrames dim value of input should be more than 1",
                 return false);

    // lengthOpt check
    if (istftAnyParms.lengthOpt != 0) {
        istftAnyParms.lengthOpt = 0;
        ASDSIP_LOG(WARN) << "warning: Currently, the supported lengthOpt is only 0.";
    }

    // onesided = true 则 n_fft / 2 + 1 = fft_size; 否则 n_fft = fft_size
    // 前置约束：本函数入口已无条件将 onesidedOpt 强制改写为 false（true 仅触发 WARN），
    // onesided=true 分支静态不可达已删除（issue #487）；若后续放开 onesided 支持，
    // 需恢复 n_fft / 2 + 1 == fft_size 分支
    if (istftAnyParms.nFft != fftSize) {
        ASDSIP_LOG(ERROR) << "expected the frequency dimension (3rd to the last) of the input tensor to "
                          << "match n_fft when onesided=False, but got " << fftSize;
        return false;
    }

    // 0 < hop_length && hop_length <= win_length)
    if (!(0 < istftAnyParms.hopLengthOpt && istftAnyParms.hopLengthOpt <= istftAnyParms.winLengthOpt)) {
        ASDSIP_LOG(ERROR) << "expected 0 < hop_length <= win_length ";
        return false;
    }

    // 0 < win_length && win_length == n_fft
    if (!(istftAnyParms.winLengthOpt > 0 && istftAnyParms.winLengthOpt == istftAnyParms.nFft)) {
        ASDSIP_LOG(ERROR) << "expected 0 < win_length == n_fft ";
        return false;
    }

    ASDSIP_CHECK(istftAnyParms.nFft < SUPPORTED_MAX_N_FFT, "Currently, the nfft size should be less than 1500",
                 return false);
    ASDSIP_CHECK(istftAnyParms.hopLengthOpt < SUPPORTED_MAX_N_FFT,
                 "Currently, the hoplen size should be less than 1500.", return false);

    if (!IstftCheckShapeOverflow(istftAnyParms)) {
        return false;
    }

    int64_t expectedSliceSignalLen = ComputerExpectedSliceSignalLen(istftAnyParms);
    istftAnyParms.outSignalLen = expectedSliceSignalLen;

    return true;
}

bool IstftWindowTensorCheck(struct IstftDesc& istftAnyParms, const aclTensor* window)
{
    int64_t* realInputDims = nullptr;
    uint64_t realDim = 0;
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;

    // window dtype float
    auto ret = aclGetDataType(window, &dataType);
    if (ret != ::ACL_SUCCESS) {
        ASDSIP_LOG(ERROR) << "Invalid window tensor!";
        return false;
    }

    if (dataType != aclDataType::ACL_FLOAT) {
        // 文案与实际校验条件一致（issue #487）：本函数仅放行 ACL_FLOAT
        ASDSIP_LOG(ERROR) << "Invalid iwindow tensor dtype! Only support float!";
        return false;
    }
    istftAnyParms.windowDtype = static_cast<int64_t>(dataType);

    // shape [window_len] window_len = n_fft
    ret = aclGetViewShape(window, &realInputDims, &realDim);
    if (ret != ::ACL_SUCCESS || realDim != WINDOW_SUPPORTED_DIM) {
        ASDSIP_LOG(ERROR) << "Invalid window tensor! Only 1-dimensional tensors are supported!";
        if (realInputDims != nullptr) {
            delete[] realInputDims;
            realInputDims = nullptr;
        }
        return false;
    }
    if (*realInputDims != istftAnyParms.winLengthOpt || *realInputDims != istftAnyParms.nFft) {
        ASDSIP_LOG(ERROR) << "Invalid window tensor! Window length should be equal to n_fft, "
                          << "and Window length should be equal to winLengthOpt";
        delete[] realInputDims;
        realInputDims = nullptr;
        return false;
    }

    delete[] realInputDims;
    realInputDims = nullptr;

    return true;
}

bool IstftOutTensorCheck(struct IstftDesc& istftAnyParms, const aclTensor* output)
{
    // dtype cp64 or fp32
    int64_t* realInputDims = nullptr;
    uint64_t realDim = 0;
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    auto ret = aclGetDataType(output, &dataType);
    if (ret != ::ACL_SUCCESS) {
        ASDSIP_LOG(ERROR) << "Invalid output tensor!";
        return false;
    }

    if (istftAnyParms.returnComplex && dataType != aclDataType::ACL_COMPLEX64) {
        ASDSIP_LOG(ERROR) << "Invalid output tensor! It should be complex64!";
        return false;
    }

    if (!istftAnyParms.returnComplex && dataType != aclDataType::ACL_FLOAT) {
        ASDSIP_LOG(ERROR) << "Invalid output tensor! It should be float!";
        return false;
    }

    // shape [channel, signalLen]
    ret = aclGetViewShape(output, &realInputDims, &realDim);
    if (ret != ::ACL_SUCCESS || realDim != OUTPUT_SUPPORTED_DIM) {
        if (realInputDims != nullptr) {
            delete[] realInputDims;
            realInputDims = nullptr;
        }
        ASDSIP_LOG(ERROR) << "Invalid out tensor! Only 2-dimensional tensors are supported!";
        return false;
    }

    // compare out and in
    if (istftAnyParms.channel != realInputDims[CHANNEL_DIM]) {
        ASDSIP_LOG(ERROR)
            << "Invalid out tensor shape! The channel dim in out tensor should be equal to in input tensor!";
        delete[] realInputDims;
        realInputDims = nullptr;
        return false;
    }

    int64_t expectedSliceSignalLen = ComputerExpectedSliceSignalLen(istftAnyParms);
    if (expectedSliceSignalLen != realInputDims[OUT_SIGNAL_LEN_DIM]) {
        ASDSIP_LOG(ERROR) << "Invalid signal dim in out tensor! Expected is " << expectedSliceSignalLen
                          << " , actually is " << realInputDims[OUT_SIGNAL_LEN_DIM];
        delete[] realInputDims;
        realInputDims = nullptr;
        return false;
    }

    delete[] realInputDims;
    realInputDims = nullptr;
    return true;
}

bool IstftWindowAndOutTensorCheck(struct IstftDesc& istftAnyParms, const aclTensor* window, const aclTensor* output)
{
    if (!IstftOutTensorCheck(istftAnyParms, output)) {
        return false;
    }
    return IstftWindowTensorCheck(istftAnyParms, window);
}

bool MakePlan1DFft(asdFftHandle handle, struct IstftDesc& istftAnyParms)
{
    // 维度重排，转化为库上能处理的shape
    int64_t sipFftSize = istftAnyParms.fftSize;
    int64_t batch = istftAnyParms.channel * istftAnyParms.nFrames;

    istftAnyParms.sipFftSize = sipFftSize;
    istftAnyParms.sipFftBatch = batch;

    // 根据return_complexOpt 选择c2c 或者 c2r 进行make 1d fft
    if (istftAnyParms.returnComplex) {
        ASDSIP_LOG(DEBUG) << "MakePlan1DFft:" << "ASCEND_FFT_C2C ";
        ASDSIP_CHECK(asdFftMakePlan1D(handle, istftAnyParms.nFft, asdFftType::ASCEND_FFT_C2C,
                                      asdFftDirection::ASCEND_FFT_INVERSE, batch) == AsdSip::ErrorType::ACL_SUCCESS,
                     "c2c asdFftMakePlan1D make plan failed.", return false);
    } else {
        ASDSIP_LOG(DEBUG) << "MakePlan1DFft:" << "ASCEND_FFT_C2R ";
        ASDSIP_CHECK(asdFftMakePlan1D(handle, istftAnyParms.nFft, asdFftType::ASCEND_FFT_C2R,
                                      asdFftDirection::ASCEND_FFT_FORWARD, batch) == AsdSip::ErrorType::ACL_SUCCESS,
                     "c2r asdFftMakePlan1D make plan failed.", return false);
    }
    ASDSIP_LOG(DEBUG) << "MakePlan1DFft" << " success!";
    return true;
}

/*
 * istft make plan
 * 1: make c2c/c2r plan; 2: add istft exec steps
 */
AspbStatus asdFftIstftMakePlan(asdFftHandle handle, const aclTensor* input, const int64_t nFft,
                               const int64_t hopLengthOpt, const int64_t winLengthOpt, const bool center,
                               const bool normalized, const bool onesidedOpt, int64_t lengthOpt,
                               const bool returnComplex)
{
    // 入口存在性查询与 asdFftCreate/asdFftDestroy 互斥（issue #715）：plans 容器的无锁读
    // 与并发 insert/erase 构成数据竞争（UB）；此处尚未持有任何锁，与下方 MakePlan1DFft
    // 内部的加锁无自锁风险
    {
        std::lock_guard<std::mutex> lock(fft_mtx);
        ASDSIP_ECHECK(FFTPlanCache::doesPlanExist(handle), "fft istft get cached plan failed.",
                      ErrorType::ACL_ERROR_INVALID_PARAM);
    }

    struct IstftDesc istftAnyParms = {0,
                                      0,
                                      0,
                                      0,
                                      0,
                                      0,
                                      0,
                                      nFft,
                                      hopLengthOpt,
                                      winLengthOpt,
                                      center,
                                      normalized,
                                      onesidedOpt,
                                      lengthOpt,
                                      returnComplex};
    ASDSIP_ECHECK(IstftParamsCheck(istftAnyParms, input), "fft istft params check failed.",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    // make c2c/c2r plan
    ASDSIP_ECHECK(MakePlan1DFft(handle, istftAnyParms), "fft istft make plan failed.",
                  ErrorType::ACL_ERROR_INTERNAL_ERROR);

    // 对共享 plan 的查询与突变段加锁（issue #188/#715）：istftDesc 赋值与 InitIstftSteps 对
    // plan.steps 的 push_back/swap 须与各 exec 入口互斥，避免并发数据竞争；
    // getPlan 亦须在锁内完成——MakePlan1DFft 释放锁后 handle 可能已被并发 asdFftDestroy
    // 销毁，无锁的 plans.at(handle) 会抛 std::out_of_range 穿透 extern "C" 边界导致宿主
    // terminate；锁内先复核存在性再取 plan，使查询与突变对 create/destroy 原子。
    // 注意不能包住整个函数——上方 MakePlan1DFft 已调用持非递归 fft_mtx 的
    // asdFftMakePlan1D，外层再加锁会自锁死锁
    {
        std::lock_guard<std::mutex> lock(fft_mtx);
        if (!FFTPlanCache::doesPlanExist(handle)) {
            ASDSIP_LOG(ERROR) << "fft istft cached plan destroyed concurrently.";
            return ErrorType::ACL_ERROR_INVALID_PARAM;
        }
        FFTPlan& plan = FFTPlanCache::getPlan(handle);
        plan.istftDesc = istftAnyParms;

        // getIstftCore 初始化失败会抛异常，在 API 边界统一翻译为错误码（issue #131 同类加固）
        try {
            InitIstftSteps(plan, istftAnyParms);
        } catch (const std::exception& e) {
            plan.steps.clear();
            plan.markFailed();
            ASDSIP_LOG(ERROR) << "asdFftIstftMakePlan failed: " << e.what();
            return ErrorType::ACL_ERROR_INTERNAL_ERROR;
        }
    }
    return AsdSip::ErrorType::ACL_SUCCESS;
}

AspbStatus asdFftExecIstft(asdFftHandle handle, const aclTensor* input, const aclTensor* windowOpt,
                           const aclTensor* output)
{
    std::lock_guard<std::mutex> lock(fft_mtx);
    if (!FFTPlanCache::doesPlanExist(handle)) {
        ASDSIP_LOG(ERROR) << "Invalid handle.";
        return ErrorType::ACL_ERROR_INVALID_PARAM;
    }
    FFTPlan& plan = FFTPlanCache::getPlan(handle);

    // istft plan 由 asdFftIstftMakePlan 创建，returnComplex=false 已在 IstftParamsCheck
    // 无条件强制改写为 true，plan.fftType 恒为 C2C；原 else 分支（MatchIstftC2R）仅能被
    // 非 istft 的裸 C2R plan 句柄触达且必被 istftDesc 比对拒绝，其契约自相矛盾
    // （fftSize 维须同时等于 nFft 与 nFft/2+1），删除死代码并显式拒绝非 C2C plan 保持
    // 拦截口径（issue #608）
    ASDSIP_ECHECK(plan.fftType == asdFftType::ASCEND_FFT_C2C, "plan is not an istft c2c plan",
                  ErrorType::ACL_ERROR_INVALID_PARAM);
    ASDSIP_ECHECK(MatchIstftC2C(plan, input), "input does not match c2c plan", ErrorType::ACL_ERROR_INVALID_PARAM);

    // window and out check
    ASDSIP_ECHECK(IstftWindowAndOutTensorCheck(plan.istftDesc, windowOpt, output), "Invalid window or out param!",
                  ErrorType::ACL_ERROR_INVALID_PARAM);

    return asdFftExecIstftV2(plan, input, windowOpt, output);
}
} // namespace AsdSip
