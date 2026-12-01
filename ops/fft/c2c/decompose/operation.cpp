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
#include <mki/base/operation_base.h>
#include <mki/utils/platform/platform_info.h>
#include <mki_loader/op_register.h>
#include "params/fft_c2c_decompose.h"
#include "utils/assert.h"

namespace AsdSip {
using namespace Mki;
using OpParam::FftC2CDecompose;
class FftC2CDecomposeOperation : public OperationBase {
public:
    explicit FftC2CDecomposeOperation(const std::string& name) noexcept : OperationBase(name) {}
    int64_t GetInputNum(const Any& p) const override { return p.Type() == typeid(FftC2CDecompose) ? 2 : 0; }
    Kernel* GetBestKernel(const LaunchParam& p) const override
    {
        return IsConsistent(p) && p.GetParam().Type() == typeid(FftC2CDecompose) ?
                   GetKernelByName("FftC2CDecomposeKernel") :
                   nullptr;
    }

protected:
    Status InferShapeImpl(const LaunchParam& launch, SVector<Tensor>& outputs) const override
    {
        ASDSIP_CHECK(launch.GetParam().Type() == typeid(FftC2CDecompose) && launch.GetInTensorCount() == 2 &&
                         outputs.size() == 1,
                     "Invalid C2C decomposition arguments", return Status::FailStatus(ERROR_INFERSHAPE_ERROR));
        const auto& p = AnyCast<FftC2CDecompose>(launch.GetParam());
        ASDSIP_CHECK(p.Valid(), "Invalid C2C decomposition shape", return Status::FailStatus(ERROR_INFERSHAPE_ERROR));
        outputs[0].desc = {
            p.RealOutput() ? TENSOR_DTYPE_FLOAT : TENSOR_DTYPE_COMPLEX64, TENSOR_FORMAT_ND, {p.OutputLength()}, {}, 0};
        return Status::OkStatus();
    }
};

class FftC2CDecomposeKernel : public KernelBase {
public:
    using KernelBase::KernelBase;
    bool CanSupport(const LaunchParam& launch) const override
    {
        if (PlatformInfo::Instance().GetPlatformType() != PlatformType::ASCEND_950 ||
            launch.GetParam().Type() != typeid(FftC2CDecompose) || launch.GetInTensorCount() != 2 ||
            launch.GetOutTensorCount() != 1)
            return false;
        const auto& p = AnyCast<FftC2CDecompose>(launch.GetParam());
        const auto valid = [](const Tensor& tensor, int length, bool real) {
            return tensor.desc.dtype == (real ? TENSOR_DTYPE_FLOAT : TENSOR_DTYPE_COMPLEX64) && tensor.IsContiguous() &&
                   tensor.desc.offset == 0 && tensor.desc.dims.size() == 1 && tensor.desc.dims[0] == length;
        };
        return p.Valid() && valid(launch.GetInTensor(0), p.InputLength(), p.RealInput()) &&
               valid(launch.GetInTensor(1), p.CoefficientLength(), false) &&
               valid(launch.GetOutTensor(0), p.OutputLength(), p.RealOutput());
    }
    uint64_t GetTilingSize(const LaunchParam&) const override { return sizeof(FftC2CDecompose); }
    Status InitImpl(const LaunchParam& launch) override
    {
        ASDSIP_CHECK(CanSupport(launch), "Unsupported C2C decomposition",
                     return Status::FailStatus(ERROR_INVALID_VALUE));
        const auto& p = AnyCast<FftC2CDecompose>(launch.GetParam());
        const auto cores = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR);
        ASDSIP_CHECK(cores > 0 && kernelInfo_.GetTilingHostAddr(), "Missing decomposition AIV or tiling",
                     return Status::FailStatus(ERROR_INVALID_VALUE));
        *reinterpret_cast<FftC2CDecompose*>(kernelInfo_.GetTilingHostAddr()) = p;
        kernelInfo_.SetBlockDim(std::min<int64_t>(cores, (int64_t(p.OutputLength()) + 255) / 256));
        kernelInfo_.SetTilingId(0);
        kernelInfo_.SetLocalMemorySize(0);
        kernelInfo_.GetScratchSizes() = {0};
        return Status::OkStatus();
    }
};

REG_OPERATION(FftC2CDecomposeOperation);
REG_KERNEL_BASE(FftC2CDecomposeKernel);
} // namespace AsdSip
