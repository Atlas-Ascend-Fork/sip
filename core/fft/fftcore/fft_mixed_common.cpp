/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fftcore/fft_mixed_common_core.h"

#include <mki/utils/platform/platform_info.h>
#include <mki/utils/rt/rt.h>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <iostream>
#include <cstdlib>
#include "params/fft_c2c_split_plan.h"
#include "params/fft_c2c_whole_plan.h"
#include "params/fft_c2r_split_plan.h"
#include "params/fft_r2c_split_plan.h"
#include "ops.h"
#include "regbase_large_twiddle_plan.h"
using namespace AsdSip;
using namespace Mki;
using namespace AsdSip::OpParam;
namespace {
Tensor Signal(int64_t count, void* data = nullptr)
{
    Tensor t;
    t.desc = {TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, {count}, {}, 0};
    t.dataSize = count * sizeof(float);
    t.data = data;
    return t;
}
class RowLayoutLaunch {
public:
    ~RowLayoutLaunch()
    {
        if (tiling_)
            MkiRtMemFreeDevice(tiling_);
    }
    bool Init(FftC2CRowLayout param)
    {
        if (!param.Valid())
            return false;
        launch_.SetParam(param);
        launch_.AddInTensor(Signal(param.InputFloats()));
        launch_.AddOutTensor(Signal(param.OutputFloats()));
        auto* op = Ops::Instance().GetOperationByName("FftC2CRowLayoutOperation");
        if (!op || !op->InferShape(launch_).Ok())
            return false;
        kernel_.reset(op->GetBestKernel(launch_));
        if (!kernel_ || !kernel_->CanSupport(launch_))
            return false;
        kernel_->SetLaunchWithTiling(false);
        const auto bytes = kernel_->GetTilingSize(launch_);
        hostTiling_.resize(bytes, 0);
        kernel_->SetTilingHostAddr(hostTiling_.data(), bytes);
        if (!kernel_->Init(launch_).Ok() || MkiRtMemMallocDevice(&tiling_, bytes, MKIRT_MEM_DEFAULT) != MKIRT_SUCCESS ||
            MkiRtMemCopy(tiling_, bytes, hostTiling_.data(), bytes, MKIRT_MEMCOPY_HOST_TO_DEVICE) != MKIRT_SUCCESS)
            return false;
        run_.SetTilingDeviceAddr(static_cast<uint8_t*>(tiling_));
        return true;
    }
    void Run(void* input, void* output, void* stream)
    {
        launch_.GetInTensor(0).data = input;
        launch_.GetOutTensor(0).data = output;
        run_.SetStream(stream);
        if (!kernel_->Run(launch_, run_).Ok())
            throw std::runtime_error("C2C row layout launch failed");
    }

private:
    LaunchParam launch_;
    RunInfo run_;
    std::unique_ptr<Kernel> kernel_;
    void* tiling_ = nullptr;
    std::vector<uint8_t> hostTiling_;
};
} // namespace
struct FftMixedCommonCore::Impl {
    FftMixedCommon param;
    LaunchParam launch;
    RunInfo run;
    std::unique_ptr<Kernel> kernel;
    void* tw = nullptr;
    void* tiling = nullptr;
    std::vector<uint8_t> hostTiling;
    bool paddedRows = false;
    row_split::Plan split;
    c2r_split::Plan realSplit;
    c2r_split::VecTailSchedule vecTail;
    int forwardRadix = 0;
    bool forwardCombined = false;
    RowLayoutLaunch pack, unpack;
    ~Impl()
    {
        if (tw)
            MkiRtMemFreeDevice(tw);
        if (tiling)
            MkiRtMemFreeDevice(tiling);
    }
};
FftMixedCommonCore::FftMixedCommonCore(FftMixedCommon param) : impl_(std::make_unique<Impl>()) { impl_->param = param; }
FftMixedCommonCore::~FftMixedCommonCore() = default;
bool FftMixedCommonCore::init()
{
    auto& p = *impl_;
    if (!ValidMixedCommon(p.param))
        return false;
    p.param.phasedRealOutput = false;
    p.param.hermitianTail = -1;
    p.param.alignedComplexRows = p.param.pass == MixedCommonPass::Complex;
    p.paddedRows = p.param.alignedComplexRows && p.param.n % 4 != 0;
    const char* pipeline = std::getenv("ASDSIP_FFT_REAL_CUBE_PIPELINE");
    p.param.allowRealCubePipeline = !pipeline || std::string(pipeline) != "0";
#ifdef ASDSIP_C2C_ROW_SPLIT
    // Short inverse rows stay in one kernel, with a complete 32-byte output group per AIV.
    const bool scheduleHermitian = p.param.pass == MixedCommonPass::Hermitian && p.param.inverse &&
                                   p.param.cubeTailAllowed && !p.param.real2dAxis && !p.param.complex2dAxis &&
                                   p.param.n >= REAL_MIXED_MIN_LENGTH;
    if (scheduleHermitian) {
        c2r_split::PlanHermitianTail(p.param, PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR),
                                     PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_CUBE));
    }
#endif
    auto cube = SelectCubeTail(p.param);
    const bool complexRows = p.param.pass == MixedCommonPass::Complex && !p.param.complex2dAxis;
    const int aiv = complexRows ? PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR) : 0;
    const int aic = complexRows && cube.tail ? PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_CUBE) : 0;
    const bool ordered = CanOrderC2CStores(p.param, cube.tail != 0, aiv, aic);
    if (p.paddedRows && complexRows && p.param.cubeTailAllowed) {
        // N=1,2 use compact groups of four or two rows, including the final partial group.
        const int group = C2CCompactRowGroup(p.param.n);
        p.paddedRows = p.param.n > 2 && !C2CCompactRowsBalanced(p.param.rows, group, cube.tail != 0, aiv, aic);
        p.param.alignedComplexRows = p.paddedRows;
    }
    std::vector<float> tw;
    tw.resize(MixedCommonCoeffFloats(p.param));
    const double sign = p.param.inverse ? 1.0 : -1.0;
    for (int64_t k = 0; k < p.param.n; ++k) {
        const double angle = sign * 6.28318530717958647692 * double(k) / double(p.param.n);
        // 与 regbase_large::TwiddleCos 的整数相位判定同口径：四分之一相位 cos 精确置 0；
        // sin 项在半周期相位（2*k==n）精确置 0，避免大输入下正交分量残留被放大
        tw[2 * k] = fft::regbase_large::TwiddleCos(k, p.param.n, angle);
        tw[2 * k + 1] = (2 * k == p.param.n) ? 0.0f : float(std::sin(angle));
    }
#ifdef ASDSIP_C2C_ROW_SPLIT
    if (p.param.pass == MixedCommonPass::Complex && !p.param.inverse && !p.param.complex2dAxis && cube.tail &&
        !cube.direct) {
        row_split::Prepare(p.split, p.param, cube, aiv, aic, tw);
    }
#endif
    C2CWholePlan whole{cube};
    const uint64_t l1Bytes = !p.split.shards && IndependentC2C(p.param) && cube.kBlocks > 1 ?
                                 PlatformInfo::Instance().GetL1Size() :
                                 0;
    if (!p.split.shards && (IndependentC2C(p.param) || InverseFusedRow(p.param))) {
        // A single row has no neighbour. Otherwise the ordered kernel owns the boundary.
        if (p.paddedRows && (ordered || p.param.rows == 1)) {
            p.param.alignedComplexRows = false;
            p.paddedRows = false;
        }
        whole = BuildWholeC2CPlan(p.param, cube, aiv, aic, l1Bytes);
        cube = whole.cube;
    }
    if (cube.tail) {
        const int q = cube.tail, half = q / 2, width = cube.width;
        float* cosine = tw.data() + CubeWeightOffset(p.param.n);
        float* sine = cosine + cube.outBlocks * cube.kBlocks * width * width;
        const int columns = whole.vectorDc ? half : half + 1;
        for (int i = 1; i <= half; ++i) {
            for (int col = 0; col < columns; ++col) {
                const int block = col / width * cube.kBlocks + (i - 1) / width;
                const int offset = (block * width + (i - 1) % width) * width + col % width;
                if (col == half) {
                    cosine[offset] = 1.0f;
                    continue;
                }
                const int root = 2 * (p.param.n / q) * ((i * (col + 1)) % q);
                cosine[offset] = tw[root];
                sine[offset] = -tw[root + 1];
            }
        }
    }
#ifdef ASDSIP_C2C_ROW_SPLIT
    if (scheduleHermitian) {
        const int aiv = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR);
        const int aic = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_CUBE);
        c2r_split::ScheduleHermitian(p.realSplit, p.param, cube, aiv, aic, tw);
        p.vecTail = c2r_split::PlanVecTail(p.realSplit);
    } else if (p.param.pass == MixedCommonPass::Real && cube.tail) {
        const int vectors = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR);
        const int cubes = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_CUBE);
        p.forwardRadix = r2c_split::PrepareForward(p.realSplit, p.param, cube, vectors, cubes);
        if (p.forwardRadix) {
            r2c_split::PackForwardRoots(p.realSplit, p.forwardRadix, tw);
            p.forwardCombined = r2c_split::FuseForwardOutput(p.realSplit);
        }
    }
#endif
    if (MkiRtMemMallocDevice(&p.tw, tw.size() * sizeof(float), MKIRT_MEM_DEFAULT) != MKIRT_SUCCESS ||
        MkiRtMemCopy(p.tw, tw.size() * sizeof(float), tw.data(), tw.size() * sizeof(float),
                     MKIRT_MEMCOPY_HOST_TO_DEVICE) != MKIRT_SUCCESS)
        return false;
    if (p.realSplit.shards) {
        const auto& s = p.realSplit;
        if (MkiRtMemMallocDevice(&p.tiling, sizeof(s), MKIRT_MEM_DEFAULT) != MKIRT_SUCCESS ||
            MkiRtMemCopy(p.tiling, sizeof(s), &s, sizeof(s), MKIRT_MEMCOPY_HOST_TO_DEVICE) != MKIRT_SUCCESS)
            return false;
        const char* trace = std::getenv("ASDSIP_FFT_PLAN_TRACE");
        if (trace && std::string(trace) == "1")
            std::cerr << "ASDSIP_MIXED_FFT N=" << s.n << " batch=" << s.batch << " pass=" << int(p.param.pass)
                      << " inverse=" << p.param.inverse << " cube_tail=" << bool(cube.tail) << " tail=" << cube.tail
                      << " split_aiv_per_row=" << s.shards << " prefix_blocks=" << s.prefixBlocks
                      << " cube_blocks=" << s.cubeBlocks << " groups_per_row=" << s.groups << " span=" << s.span
                      << " compact_blocks=" << s.outputBlocks << (p.forwardCombined ? " output_in_tail=1" : "")
                      << " vec_parts=" << p.vecTail.parts << " fold_odd=" << p.vecTail.foldOdd << std::endl;
        return true;
    }
    if (p.split.shards) {
        const auto& s = p.split;
        if (MkiRtMemMallocDevice(&p.tiling, sizeof(s), MKIRT_MEM_DEFAULT) != MKIRT_SUCCESS ||
            MkiRtMemCopy(p.tiling, sizeof(s), &s, sizeof(s), MKIRT_MEMCOPY_HOST_TO_DEVICE) != MKIRT_SUCCESS)
            return false;
        const char* trace = std::getenv("ASDSIP_FFT_PLAN_TRACE");
        if (trace && std::string(trace) == "1")
            std::cerr << "ASDSIP_MIXED_FFT N=" << s.n << " batch=" << s.batch
                      << " pass=0 inverse=0 cube_tail=1 tail=" << s.q << " split_aiv_per_row=" << s.shards
                      << " prefix_blocks=" << s.batch * s.shards << " cube_blocks=" << s.cubeBlocks
                      << " tail_policy=" << (s.tailAivs ? 1 : 0) << " reference_rounds=" << s.referenceRounds
                      << " tail_active_aiv=" << (s.tailAivs ? s.tailAivs : std::min(2 * s.cubeBlocks, s.cube.rows))
                      << " tail_aiv=" << 2 * s.cubeBlocks
                      << " tail_lanes=" << (s.tailAivs ? s.tailLanes : row_split::REFERENCE_LANES) << " span=" << s.span
                      << " compact_blocks=" << s.outputBlocks << " store_phases=" << s.storePhases
                      << " split_workspace_bytes=" << (s.outputBlocks ? 2 : 1) * s.workspaceFloats * sizeof(float)
                      << std::endl;
        return true;
    }
    p.launch.SetParam(p.param);
    p.launch.AddInTensor(Signal(MixedCommonStorageFloats(p.param, false)));
    p.launch.AddInTensor(Signal(int64_t(tw.size()), p.tw));
    p.launch.AddOutTensor(Signal(MixedCommonStorageFloats(p.param, true)));
    const std::string name = "FftMixedCommonOperation";
    auto* op = Ops::Instance().GetOperationByName(name);
    if (!op || !op->InferShape(p.launch).Ok())
        return false;
    p.kernel.reset(op->GetBestKernel(p.launch));
    if (!p.kernel || !p.kernel->CanSupport(p.launch))
        return false;
    p.kernel->SetLaunchWithTiling(false);
    const auto bytes = p.kernel->GetTilingSize(p.launch);
    p.hostTiling.resize(bytes, 0);
    p.kernel->SetTilingHostAddr(p.hostTiling.data(), bytes);
    if (!p.kernel->Init(p.launch).Ok() || MkiRtMemMallocDevice(&p.tiling, bytes, MKIRT_MEM_DEFAULT) != MKIRT_SUCCESS ||
        MkiRtMemCopy(p.tiling, bytes, p.hostTiling.data(), bytes, MKIRT_MEMCOPY_HOST_TO_DEVICE) != MKIRT_SUCCESS)
        return false;
    p.run.SetTilingDeviceAddr(static_cast<uint8_t*>(p.tiling));
    if (p.paddedRows) {
        const int n = int(p.param.n), rows = int(p.param.rows), stride = int(C2CAlignedRowFloats(n));
        if (!p.pack.Init({n, rows, 2 * n, stride}) || !p.unpack.Init({n, rows, stride, 2 * n}))
            return false;
    }
    if (p.param.alignedRealOutput && !p.param.phasedRealOutput && p.param.n % 8) {
        const int n = int(p.param.n);
        if (!p.unpack.Init({n, int(p.param.rows), (n + 7) / 8 * 8, n}))
            return false;
    }
    const char* trace = std::getenv("ASDSIP_FFT_PLAN_TRACE");
    if (trace && std::string(trace) == "1") {
        const auto& layout = cube;
        std::cerr << "ASDSIP_MIXED_FFT N=" << p.param.n << " batch=" << p.param.rows << " pass=" << int(p.param.pass)
                  << " inverse=" << p.param.inverse << " cube_tail=" << bool(cube.tail) << " tail=" << cube.tail
                  << " lanes=" << layout.lanes << " width=" << layout.width
                  << " rows_per_aiv_tile=" << layout.rowsPerAivTile
                  << " real_pipeline=" << UseRealCubePipeline(p.param, layout) << " real_resident="
                  << (p.param.pass != MixedCommonPass::Complex && cube.kBlocks == 1 && cube.outBlocks == 1)
                  << " two_frequency=" << (p.param.n >= 1824) << " aligned_complex_rows=" << p.param.alignedComplexRows
                  << " vector_dc=" << whole.vectorDc << " fused_rows=" << whole.rows << " l1_bytes=" << l1Bytes
                  << " l1_weights=" << whole.cacheWeights << " pipeline_groups=" << whole.pipeline
                  << " reuse_pack=" << whole.reusePack << " reuse_l0a=" << whole.cacheWeights
                  << " batch_k=" << whole.cacheWeights << " ordered_store=" << ordered
                  << " layout_conversion=" << p.paddedRows << " aligned_real_output=" << p.param.alignedRealOutput
                  << " phased_real_output=" << p.param.phasedRealOutput
                  << " block_dim=" << p.kernel->GetKernelInfo().GetBlockDim() << '\n';
    }
    return true;
}
void FftMixedCommonCore::Run(Tensor& x, Tensor& y, void* stream, workspace::Workspace& w)
{
    Run(x.data, y.data, stream, w);
}
size_t FftMixedCommonCore::EstimateWorkspaceSize()
{
    if (impl_->forwardRadix)
        return getAlignedSize(2 * impl_->realSplit.workspaceFloats * sizeof(float));
    if (impl_->realSplit.shards)
        return getAlignedSize(c2r_split::SplitWorkspaceFloats(impl_->realSplit) * sizeof(float));
    if (impl_->split.shards)
        return getAlignedSize((impl_->split.outputBlocks ? 2 : 1) * impl_->split.workspaceFloats * sizeof(float));
    if (impl_->paddedRows)
        return 2 * getAlignedSize(MixedCommonStorageFloats(impl_->param, true) * sizeof(float));
    return getAlignedSize(MixedCommonStorageFloats(impl_->param, true) * sizeof(float));
}
void FftMixedCommonCore::Run(void* x, void* y, void* stream, workspace::Workspace& workspace)
{
    auto& p = *impl_;
    const size_t inBytes = MixedCommonFloats(p.param, false) * sizeof(float);
    const size_t outBytes = MixedCommonFloats(p.param, true) * sizeof(float);
    const auto in = reinterpret_cast<uintptr_t>(x), out = reinterpret_cast<uintptr_t>(y);
    if (!in || !out || in % 32 || out % 32 || (in != out && (in < out ? out - in < inBytes : in - out < outBytes)))
        throw std::invalid_argument("Mixed FFT requires aligned disjoint buffers or exact aliasing");
#ifdef ASDSIP_C2C_ROW_SPLIT
    if (p.realSplit.shards) {
        auto* buffer = static_cast<float*>(workspace.allocate(EstimateWorkspaceSize()));
        if (p.forwardRadix)
            r2c_split::launch_r2c_split(&p.realSplit, stream, static_cast<float*>(x), static_cast<float*>(p.tw), buffer,
                                        static_cast<float*>(y), static_cast<c2r_split::Plan*>(p.tiling), p.forwardRadix,
                                        p.forwardCombined);
        else
            c2r_split::launch_c2r_split(&p.realSplit, stream, static_cast<float*>(x), static_cast<float*>(p.tw), buffer,
                                        static_cast<float*>(y), static_cast<c2r_split::Plan*>(p.tiling), &p.vecTail);
        workspace.recycleLast();
        return;
    }
    if (p.split.shards) {
        auto* buffer = static_cast<float*>(workspace.allocate(EstimateWorkspaceSize()));
        if (p.split.tailAivs)
            row_split::launch_row_split_dynamic(&p.split, stream, static_cast<float*>(x), static_cast<float*>(p.tw),
                                                buffer, static_cast<float*>(y),
                                                static_cast<row_split::Plan*>(p.tiling));
        else
            row_split::launch_row_split(&p.split, stream, static_cast<float*>(x), static_cast<float*>(p.tw), buffer,
                                        static_cast<float*>(y), static_cast<row_split::Plan*>(p.tiling));
        workspace.recycleLast();
        return;
    }
#endif
    if (p.paddedRows) {
        const size_t rowBufferBytes = getAlignedSize(MixedCommonStorageFloats(p.param, true) * sizeof(float));
        auto* storage = static_cast<uint8_t*>(workspace.allocate(2 * rowBufferBytes));
        try {
            // Stream ordering also makes exact input/output aliasing safe:
            // consume the entire compact input before writing the final output.
            p.pack.Run(x, storage, stream);
            p.launch.GetInTensor(0).data = storage;
            p.launch.GetOutTensor(0).data = storage + rowBufferBytes;
            p.run.SetStream(stream);
            if (!p.kernel->Run(p.launch, p.run).Ok())
                throw std::runtime_error("Mixed FFT launch failed");
            p.unpack.Run(storage + rowBufferBytes, y, stream);
        } catch (...) {
            workspace.recycleLast();
            throw;
        }
        workspace.recycleLast();
        return;
    }
    const bool alias = x == y;
    const bool compactReal = p.param.alignedRealOutput && !p.param.phasedRealOutput && p.param.n % 8;
    void* target = alias || compactReal ? workspace.allocate(EstimateWorkspaceSize()) : y;
    try {
        p.launch.GetInTensor(0).data = x;
        p.launch.GetOutTensor(0).data = target;
        p.run.SetStream(stream);
        if (!p.kernel->Run(p.launch, p.run).Ok())
            throw std::runtime_error("Mixed FFT launch failed");
        if (compactReal)
            p.unpack.Run(target, y, stream);
        else if (alias && MkiRtMemCopyAsync(y, outBytes, target, outBytes, MKIRT_MEMCOPY_DEVICE_TO_DEVICE, stream) !=
                              MKIRT_SUCCESS)
            throw std::runtime_error("Mixed FFT alias copy-back failed");
    } catch (...) {
        if (alias || compactReal)
            workspace.recycleLast();
        throw;
    }
    if (alias || compactReal)
        workspace.recycleLast();
}
