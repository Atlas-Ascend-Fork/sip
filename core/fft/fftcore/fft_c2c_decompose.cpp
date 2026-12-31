/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <acl/acl.h>
#include <mki/utils/rt/rt.h>

#ifdef ASDSIP_FFT2D_CHIRP
#include <mki/utils/platform/platform_info.h>
#include "fft_c2c_regbase_optimized_plan.h"
#include "fft_c2c_coefficients.h"

extern "C" void launch_fft2d_chirp(int blocks, void* stream, float* x, float* y, float* c, float* filter, float* tw,
                                   int n, int length, int rows, bool forward, bool complexAxis);
#endif

#include "fftcore/fft_c2c_decompose_core.h"
#include "log/log.h"
#include "ops.h"
#include "params/fft_c2c_decompose.h"

namespace AsdSip {
using namespace Mki;
using OpParam::DecomposePass;
using OpParam::FftC2CDecompose;
namespace {
using Complex = std::complex<float>;
static_assert(sizeof(Complex) == 2 * sizeof(float));
constexpr double PI = 3.1415926535897932384626433832795;
struct FreeDevice {
    void operator()(void* p) const { MkiRtMemFreeDevice(p); }
};
using DevicePtr = std::unique_ptr<void, FreeDevice>;
DevicePtr Allocate(size_t bytes)
{
    void* p = nullptr;
    if (bytes && MkiRtMemMallocDevice(&p, bytes, MKIRT_MEM_DEFAULT) != MKIRT_SUCCESS)
        throw std::runtime_error("C2C decomposition device allocation failed");
    return DevicePtr(p);
}
DevicePtr Upload(const void* data, size_t bytes)
{
    auto p = Allocate(bytes);
    if (MkiRtMemCopy(p.get(), bytes, data, bytes, MKIRT_MEMCOPY_HOST_TO_DEVICE) != MKIRT_SUCCESS)
        throw std::runtime_error("C2C decomposition coefficient or tiling upload failed");
    return p;
}
Tensor RowTensor(int count, bool real, void* data = nullptr)
{
    Tensor t;
    t.desc = {real ? TENSOR_DTYPE_FLOAT : TENSOR_DTYPE_COMPLEX64, TENSOR_FORMAT_ND, {count}, {}, 0};
    t.dataSize = static_cast<size_t>(count) * (real ? sizeof(float) : sizeof(Complex));
    t.data = data;
    return t;
}

class Stage {
public:
    void Build(FftC2CDecompose p, void* coefficients)
    {
        launch_.SetParam(p);
        launch_.AddInTensor(RowTensor(p.InputLength(), p.RealInput()));
        launch_.AddInTensor(RowTensor(p.CoefficientLength(), false, coefficients));
        launch_.AddOutTensor(RowTensor(p.OutputLength(), p.RealOutput()));
        auto* op = Ops::Instance().GetOperationByName("FftC2CDecomposeOperation");
        if (!op || !op->InferShape(launch_).Ok())
            throw std::runtime_error("C2C decomposition operation unavailable");
        kernel_.reset(op->GetBestKernel(launch_));
        if (!kernel_ || !kernel_->CanSupport(launch_))
            throw std::runtime_error("C2C decomposition kernel rejected the pass");
        kernel_->SetLaunchWithTiling(false);
        hostTiling_.resize(kernel_->GetTilingSize(launch_));
        kernel_->SetTilingHostAddr(hostTiling_.data(), hostTiling_.size());
        if (!kernel_->Init(launch_).Ok())
            throw std::runtime_error("C2C decomposition tiling failed");
        tiling_ = Upload(hostTiling_.data(), hostTiling_.size());
        run_.SetTilingDeviceAddr(static_cast<uint8_t*>(tiling_.get()));
    }
    void Run(void* input, void* output, void* stream)
    {
        launch_.GetInTensor(0).data = input;
        launch_.GetOutTensor(0).data = output;
        run_.SetStream(stream);
        run_.SetScratchDeviceAddr(static_cast<uint8_t*>(output));
        if (!kernel_->Run(launch_, run_).Ok())
            throw std::runtime_error("C2C decomposition pass launch failed");
    }

private:
    LaunchParam launch_;
    RunInfo run_;
    std::vector<uint8_t> hostTiling_;
    DevicePtr tiling_;
    std::unique_ptr<Kernel> kernel_;
};

// Build FFT(convolution kernel) once using the same device FFT as execution. A private
// stream keeps plan construction independent of the stream eventually bound by the caller.
DevicePtr KernelSpectrum(std::unique_ptr<FftOperation>& fft, const std::vector<Complex>& chirp, int length)
{
    std::vector<Complex> mirrored(length);
    mirrored[0] = std::conj(chirp[0]);
    for (size_t k = 1; k < chirp.size(); ++k)
        mirrored[k] = mirrored[length - k] = std::conj(chirp[k]);
    const size_t bytes = mirrored.size() * sizeof(Complex);
    auto input = Upload(mirrored.data(), bytes);
    auto output = Allocate(bytes);
    const size_t scratchSize = fft->EstimateWorkspaceSize();
    auto scratch = Allocate(scratchSize);
    workspace::Workspace workspace(scratch.get(), scratchSize);
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS)
        throw std::runtime_error("Cannot create Bluestein setup stream");
    try {
        fft->Run(input.get(), output.get(), stream, workspace);
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
            throw std::runtime_error("Bluestein kernel FFT failed");
    } catch (...) {
        const aclError syncRet = aclrtSynchronizeStream(stream);
        if (syncRet != ACL_SUCCESS) {
            // In-flight work may still reference both the buffers and the FFT plan's device data.
            (void)input.release();
            (void)output.release();
            (void)scratch.release();
            (void)fft.release();
            ASDSIP_LOG(ERROR) << "Bluestein cleanup synchronization failed; setup resources retained, error: "
                              << syncRet;
            throw;
        }
        aclError destroyRet = aclrtDestroyStream(stream);
        if (destroyRet != ACL_SUCCESS) {
            ASDSIP_LOG(ERROR) << "aclrtDestroyStream failed during Bluestein cleanup, error: " << destroyRet;
        }
        throw;
    }
    if (aclrtDestroyStream(stream) != ACL_SUCCESS)
        throw std::runtime_error("Cannot release Bluestein setup stream");
    return output;
}
} // namespace

struct FftC2CDecomposeCore::Impl {
    const FftC2CDecompose shape;
    int batch;
    bool forward;
    MakeChild makeChild;
    DevicePtr coefficients, spectrum;
#ifdef ASDSIP_FFT2D_CHIRP
    DevicePtr stripeRoots;
    int stripeBlocks = 0;
    int aliasRows = 0;
    bool InitStripe()
    {
        const int m = shape.inner;
        const bool complexAxis = shape.pass == DecomposePass::PadChirp;
        if ((!complexAxis && (!shape.RealChirp() || shape.RealInput() != forward)) || shape.n > 8192 ||
            (m != 1024 && m != 2048 && m != 4096 && m != 8192))
            return false;
        const int cores = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR);
        if (cores <= 0)
            return false;
        std::vector<float> roots;
        for (bool inverse : {false, true}) {
            // The long kernel reverses the filtered spectrum and reuses the forward table.
            if (inverse && m == 8192)
                break;
            const auto plan = fft::c2c::SelectRegBaseOptimized(m, batch, inverse, cores, 1);
            const auto table = fft::c2c::BuildLocalTwiddles(plan.core);
            if (table.size() != size_t(2 * m))
                return false;
            roots.insert(roots.end(), table.begin(), table.end());
        }
        stripeRoots = Upload(roots.data(), roots.size() * sizeof(float));
        BuildBluestein();
        stripeBlocks = std::min(batch, cores);
        // Only exact aliases need staging. Keep group boundaries aligned even for odd rows.
        aliasRows = std::min(batch, (1 << 20) / m);
        const size_t outputFloats = complexAxis ? 2 * shape.n : (forward ? 2 * (shape.n / 2 + 1) : shape.n);
        childBytes = getAlignedSize(outputFloats * sizeof(float) * aliasRows);
        if (std::getenv("ASDSIP_FFT_PLAN_TRACE"))
            std::cerr << "FFT2D_CHIRP n=" << shape.n << " length=" << m << " rows=" << batch << " forward=" << forward
                      << " alias_rows=" << aliasRows << " complex=" << complexAxis << " workspace=" << childBytes
                      << '\n';
        return true;
    }

    void RunStripe(void* input, void* output, size_t inRow, size_t outRow, void* stream,
                   workspace::Workspace& workspace)
    {
        const auto launch = [&](void* src, void* dst, int rows) {
            launch_fft2d_chirp(std::min(stripeBlocks, rows), stream, static_cast<float*>(src), static_cast<float*>(dst),
                               static_cast<float*>(coefficients.get()), static_cast<float*>(spectrum.get()),
                               static_cast<float*>(stripeRoots.get()), shape.n, shape.inner, rows, forward,
                               shape.pass == DecomposePass::PadChirp);
        };
        if (input != output) {
            launch(input, output, batch);
            return;
        }
        auto* stage = workspace.allocate(childBytes);
        const int groups = 1 + (batch - 1) / aliasRows;
        for (int g = 0; g < groups; ++g) {
            // R2C grows rows and must consume the final input group first. C2R shrinks them.
            const int start = (forward ? groups - 1 - g : g) * aliasRows;
            const int count = std::min(aliasRows, batch - start);
            launch(static_cast<uint8_t*>(input) + start * inRow, stage, count);
            auto* dst = static_cast<uint8_t*>(output) + start * outRow;
            const size_t bytes = count * outRow;
            if (MkiRtMemCopyAsync(dst, bytes, stage, bytes, MKIRT_MEMCOPY_DEVICE_TO_DEVICE, stream) != MKIRT_SUCCESS) {
                workspace.recycleLast();
                throw std::runtime_error("Cannot copy in-place 2D chirp output");
            }
        }
        workspace.recycleLast();
    }
#endif
    struct Group {
        int rows = 0;
        std::unique_ptr<FftOperation> first, second;
        Stage pack, middle, finish;

        size_t Scratch() const
        {
            return std::max(first->EstimateWorkspaceSize(), second ? second->EstimateWorkspaceSize() : size_t{0});
        }
        void Run(void* input, void* output, void* a, void* b, void* stream, workspace::Workspace& child, int factor)
        {
            pack.Run(input, a, stream);
            first->Run(a, b, stream, child);
            if (!second) {
                finish.Run(b, output, stream);
                return;
            }
            middle.Run(b, a, stream);
            second->Run(a, b, stream, child);
            (factor ? pack : finish).Run(b, output, stream);
        }
    };
    Group full;
    std::unique_ptr<Group> tail;
    size_t bufferBytes = 0, childBytes = 0;

    Impl(const FftC2CDecompose& shape, int batch, bool forward, MakeChild makeChild)
        : shape(shape), batch(batch), forward(forward), makeChild(makeChild)
    {}
    void BuildComposite()
    {
        const int n = shape.n, factor = shape.factor, inner = shape.inner;
        const int count = factor == 2 ? inner : n;
        std::vector<Complex> roots(count);
        const double scale = (forward ? -2.0 : 2.0) * PI / n;
        for (int k = 0; k < count; ++k)
            roots[k] = {static_cast<float>(std::cos(scale * k)), static_cast<float>(std::sin(scale * k))};
        coefficients = Upload(roots.data(), roots.size() * sizeof(Complex));
    }
    void BuildBluestein()
    {
        const int n = shape.ChirpLength(), inner = shape.inner;
        std::vector<Complex> chirp(n);
        const double scale = (forward ? -PI : PI) / n;
        for (int k = 0; k < n; ++k) {
            const double phase = scale * (int64_t(k) * k % (2LL * n));
            chirp[k] = {static_cast<float>(std::cos(phase)), static_cast<float>(std::sin(phase))};
        }
        // KernelSpectrum transforms exactly one mirrored chirp. Never use a
        // grouped plan on this single-row allocation.
        auto setup = full.rows == 1 ? nullptr : makeChild(inner, 1, true);
        spectrum = KernelSpectrum(setup ? setup : full.first, chirp, inner);
        if (shape.RealChirp() && shape.n != n) {
            // Append even-length roots after building the convolution spectrum.
            // EmitBin reads them directly, whereas ExpandBin conjugates them.
            const double angle = shape.RealInput() ? scale : -scale;
            chirp.resize(shape.n);
            for (int k = 0; k < n; ++k)
                chirp[n + k] = {static_cast<float>(std::cos(angle * k)), static_cast<float>(std::sin(angle * k))};
        }
        coefficients = Upload(chirp.data(), chirp.size() * sizeof(Complex));
    }
    void BuildGroup(Group& group, int rows)
    {
        group.rows = rows;
        auto p = shape;
        p.rows = rows;
        if (!p.Valid())
            throw std::invalid_argument("C2C group exceeds device index range");
        const int n = p.n, factor = p.factor, inner = p.inner;
        if (factor) {
            group.first = makeChild(inner, factor * rows, forward);
            if (factor <= 4) {
                group.finish.Build({DecomposePass::MergeSmall, n, factor, inner, rows}, coefficients.get());
            } else {
                group.second = makeChild(factor, inner * rows, forward);
                group.middle.Build({DecomposePass::TwiddleTranspose, n, factor, inner, rows}, coefficients.get());
            }
        } else {
            group.first = makeChild(inner, rows, true);
            group.second = makeChild(inner, rows, false);
            if (!spectrum)
                BuildBluestein();
            group.middle.Build({DecomposePass::MultiplySpectrum, p.ChirpLength(), 0, inner, rows}, spectrum.get());
            const auto finish = p.RealInput() ? DecomposePass::EmitChirp :
                                p.RealChirp() ? DecomposePass::UnpackChirp :
                                                DecomposePass::ExtractChirp;
            group.finish.Build({finish, n, 0, inner, rows}, coefficients.get());
        }
        group.pack.Build(p, coefficients.get());
        childBytes = std::max(childBytes, group.Scratch());
    }
};

FftC2CDecomposeCore::FftC2CDecomposeCore(const OpParam::FftC2CDecompose& shape, int batch, bool forward,
                                         MakeChild makeChild)
    : impl_(std::make_unique<Impl>(shape, batch, forward, makeChild))
{}
FftC2CDecomposeCore::~FftC2CDecomposeCore() = default;

bool FftC2CDecomposeCore::Init2D()
{
#ifdef ASDSIP_FFT2D_CHIRP
    auto& p = *impl_;
    if (p.batch < 1 || !p.shape.Valid())
        return false;
    if (p.InitStripe())
        return true;
#endif
    return init();
}

bool FftC2CDecomposeCore::init()
{
    auto& p = *impl_;
    if (p.batch < 1 || !p.shape.Valid())
        return false;
    if (p.shape.factor)
        p.BuildComposite();
    const int rows = p.shape.GroupRows(p.batch);
    p.BuildGroup(p.full, rows);
    if (p.batch % rows) {
        p.tail = std::make_unique<Impl::Group>();
        p.BuildGroup(*p.tail, p.batch % rows);
    }
    p.bufferBytes = getAlignedSize(static_cast<size_t>(p.shape.OutputLength()) * rows * sizeof(Complex));
    const char* trace = std::getenv("ASDSIP_FFT_PLAN_TRACE");
    if (trace && std::string(trace) == "1" && p.shape.RealChirp()) {
        std::cerr << "ASDSIP_REAL_DECOMPOSE N=" << p.shape.n << " batch=" << p.batch << " forward=" << p.forward
                  << " inner=" << p.shape.ChirpLength() << " workspace=" << EstimateWorkspaceSize()
                  << " fused_chirp=" << p.shape.inner << " group_rows=" << rows << " tail_rows=" << p.batch % rows
                  << '\n';
    } else if (trace && std::string(trace) == "1") {
        std::cerr << "ASDSIP_DECOMPOSE_FFT N=" << p.shape.n << " batch=" << p.batch << " forward=" << p.forward
                  << " factor=" << p.shape.factor << " inner=" << p.shape.inner
                  << " workspace=" << EstimateWorkspaceSize() << " group_rows=" << rows
                  << " tail_rows=" << p.batch % rows << '\n';
    }
    return true;
}
size_t FftC2CDecomposeCore::EstimateWorkspaceSize() { return 2 * impl_->bufferBytes + impl_->childBytes; }
void FftC2CDecomposeCore::Run(Tensor& input, Tensor& output, void* stream, workspace::Workspace& workspace)
{
    Run(input.data, output.data, stream, workspace);
}
void FftC2CDecomposeCore::Run(void* input, void* output, void* stream, workspace::Workspace& workspace)
{
    auto& p = *impl_;
    const auto in = reinterpret_cast<uintptr_t>(input), out = reinterpret_cast<uintptr_t>(output);
    const bool r2c = p.shape.RealInput();
    const bool c2r = p.shape.RealChirp() && !r2c;
    const size_t inRow = static_cast<size_t>(p.shape.InputLength()) * (r2c ? sizeof(float) : sizeof(Complex));
    const size_t outRow = r2c ? (p.shape.n / 2 + 1) * sizeof(Complex) :
                                p.shape.n * (c2r ? sizeof(float) : sizeof(Complex));
    if (!in || !out || (in % alignof(float)) || (out % alignof(float)) || (in < out && out - in < inRow * p.batch) ||
        (out < in && in - out < outRow * p.batch))
        throw std::invalid_argument("FFT decomposition requires disjoint or exactly aliased buffers");
#ifdef ASDSIP_FFT2D_CHIRP
    if (p.stripeBlocks) {
        p.RunStripe(input, output, inRow, outRow, stream, workspace);
        return;
    }
#endif
    auto* a = static_cast<uint8_t*>(workspace.allocate(EstimateWorkspaceSize()));
    auto* b = a + p.bufferBytes;
    try {
        workspace::Workspace child(b + p.bufferBytes, p.childBytes);
        for (int done = 0; done < p.batch;) {
            auto& group = p.batch - done >= p.full.rows ? p.full : *p.tail;
            // In-place R2C grows each row. Read the last group first to protect unread input.
            const size_t row = in == out && r2c ? p.batch - done - group.rows : done;
            group.Run(static_cast<uint8_t*>(input) + row * inRow, static_cast<uint8_t*>(output) + row * outRow, a, b,
                      stream, child, p.shape.factor);
            done += group.rows;
        }
    } catch (...) {
        workspace.recycleLast();
        throw;
    }
    workspace.recycleLast();
}

struct FftRealDecomposeCore::Impl {
    const OpParam::RealDecomposition shape;
    int batch;
    bool forward;
    FftC2CDecomposeCore::MakeChild makeChild;
    DevicePtr roots;
    struct Group {
        int rows = 0;
        std::unique_ptr<FftOperation> child;
        Stage prepare, finish;
    };
    Group full;
    std::unique_ptr<Group> tail;
    size_t bufferBytes = 0, childBytes = 0;

    Impl(int n, int batch, bool realInput, bool forward, FftC2CDecomposeCore::MakeChild makeChild)
        : shape(OpParam::PlanRealDecomposition(n, realInput)), batch(batch), forward(forward), makeChild(makeChild)
    {}

    void BuildGroup(Group& group, int rows)
    {
        auto p = shape;
        p.prepare.rows = p.finish.rows = rows;
        if (!p.prepare.Valid() || !p.finish.Valid())
            throw std::invalid_argument("Real FFT group exceeds device index range");
        group.rows = rows;
        group.child = makeChild(p.prepare.inner, rows, forward);
        group.prepare.Build(p.prepare, roots.get());
        group.finish.Build(p.finish, roots.get());
        childBytes = std::max(childBytes, group.child->EstimateWorkspaceSize());
    }
};

FftRealDecomposeCore::FftRealDecomposeCore(int n, int batch, bool realInput, bool forward,
                                           FftC2CDecomposeCore::MakeChild makeChild)
    : impl_(std::make_unique<Impl>(n, batch, realInput, forward, makeChild))
{}
FftRealDecomposeCore::~FftRealDecomposeCore() = default;

bool FftRealDecomposeCore::init()
{
    auto& p = *impl_;
    const auto& first = p.shape.prepare;
    const auto& last = p.shape.finish;
    if (p.batch < 1 || !first.Valid() || !last.Valid())
        return false;
    const int count = std::max(first.CoefficientLength(), last.CoefficientLength());
    std::vector<Complex> roots(count);
    // EmitBin uses the roots directly. ExpandBin conjugates them before the packed complex FFT.
    const double scale = (first.RealInput() == p.forward ? -2.0 : 2.0) * PI / first.n;
    for (int k = 0; k < count; ++k)
        roots[k] = {static_cast<float>(std::cos(scale * k)), static_cast<float>(std::sin(scale * k))};
    p.roots = Upload(roots.data(), roots.size() * sizeof(Complex));
    const int rows = first.GroupRows(p.batch);
    p.BuildGroup(p.full, rows);
    if (p.batch % rows) {
        p.tail = std::make_unique<Impl::Group>();
        p.BuildGroup(*p.tail, p.batch % rows);
    }
    p.bufferBytes = getAlignedSize(static_cast<size_t>(first.inner) * rows * sizeof(Complex));
    const char* trace = std::getenv("ASDSIP_FFT_PLAN_TRACE");
    if (trace && std::string(trace) == "1")
        std::cerr << "ASDSIP_REAL_DECOMPOSE N=" << first.n << " batch=" << p.batch << " forward=" << p.forward
                  << " inner=" << first.inner << " workspace=" << EstimateWorkspaceSize() << " group_rows=" << rows
                  << " tail_rows=" << p.batch % rows << '\n';
    return true;
}

size_t FftRealDecomposeCore::EstimateWorkspaceSize() { return 2 * impl_->bufferBytes + impl_->childBytes; }

void FftRealDecomposeCore::Run(Tensor& input, Tensor& output, void* stream, workspace::Workspace& workspace)
{
    Run(input.data, output.data, stream, workspace);
}

void FftRealDecomposeCore::Run(void* input, void* output, void* stream, workspace::Workspace& workspace)
{
    auto& p = *impl_;
    const int n = p.shape.prepare.n;
    const size_t realBytes = static_cast<size_t>(n) * sizeof(float);
    const size_t halfBytes = static_cast<size_t>(n / 2 + 1) * sizeof(Complex);
    const bool realInput = p.shape.prepare.RealInput();
    const size_t inRow = realInput ? realBytes : halfBytes, outRow = realInput ? halfBytes : realBytes;
    const auto in = reinterpret_cast<uintptr_t>(input), out = reinterpret_cast<uintptr_t>(output);
    if (!in || !out || in % alignof(float) || out % alignof(float) || (in < out && out - in < inRow * p.batch) ||
        (out < in && in - out < outRow * p.batch))
        throw std::invalid_argument("Real decomposition requires disjoint or exactly aliased buffers");
    auto* a = static_cast<uint8_t*>(workspace.allocate(EstimateWorkspaceSize()));
    auto* b = a + p.bufferBytes;
    try {
        workspace::Workspace childWorkspace(b + p.bufferBytes, p.childBytes);
        for (int i = 0; i < p.batch;) {
            auto& group = p.batch - i >= p.full.rows ? p.full : *p.tail;
            // C2R contracts: stage all inputs of this group before writing any
            // output. An aliased R2C grows, so consume its rows from the end.
            const size_t row = in == out && realInput ? p.batch - i - group.rows : i;
            group.prepare.Run(static_cast<uint8_t*>(input) + row * inRow, a, stream);
            group.child->Run(a, b, stream, childWorkspace);
            group.finish.Run(b, static_cast<uint8_t*>(output) + row * outRow, stream);
            i += group.rows;
        }
    } catch (...) {
        workspace.recycleLast();
        throw;
    }
    workspace.recycleLast();
}
} // namespace AsdSip
