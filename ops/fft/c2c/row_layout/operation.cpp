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
#include "params/fft_c2c_row_layout.h"
#include "utils/assert.h"

namespace AsdSip {
using namespace Mki;
using OpParam::FftC2CRowLayout;
class FftC2CRowLayoutOperation : public OperationBase {
public:
    using OperationBase::OperationBase;
    int64_t GetInputNum(const Any& p) const override { return p.Type() == typeid(FftC2CRowLayout) ? 1 : 0; }
    Kernel* GetBestKernel(const LaunchParam& p) const override
    {
        return IsConsistent(p) && p.GetParam().Type() == typeid(FftC2CRowLayout) ?
                   GetKernelByName("FftC2CRowLayoutKernel") :
                   nullptr;
    }

protected:
    Status InferShapeImpl(const LaunchParam& launch, SVector<Tensor>& outputs) const override
    {
        ASDSIP_CHECK(launch.GetParam().Type() == typeid(FftC2CRowLayout) && launch.GetInTensorCount() == 1 &&
                         outputs.size() == 1,
                     "Invalid C2C row layout arguments", return Status::FailStatus(ERROR_INFERSHAPE_ERROR));
        const auto& p = AnyCast<FftC2CRowLayout>(launch.GetParam());
        ASDSIP_CHECK(p.Valid(), "Invalid C2C row layout", return Status::FailStatus(ERROR_INFERSHAPE_ERROR));
        outputs[0].desc = {TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, {p.OutputFloats()}, {}, 0};
        return Status::OkStatus();
    }
};

class FftC2CRowLayoutKernel : public KernelBase {
public:
    using KernelBase::KernelBase;
    bool CanSupport(const LaunchParam& launch) const override
    {
        if (PlatformInfo::Instance().GetPlatformType() != PlatformType::ASCEND_950 ||
            launch.GetParam().Type() != typeid(FftC2CRowLayout) || launch.GetInTensorCount() != 1 ||
            launch.GetOutTensorCount() != 1)
            return false;
        const auto& p = AnyCast<FftC2CRowLayout>(launch.GetParam());
        const auto valid = [](const Tensor& tensor, int64_t count) {
            return tensor.desc.dtype == TENSOR_DTYPE_FLOAT && tensor.IsContiguous() && tensor.desc.offset == 0 &&
                   tensor.desc.dims.size() == 1 && tensor.desc.dims[0] == count;
        };
        return p.Valid() && valid(launch.GetInTensor(0), p.InputFloats()) &&
               valid(launch.GetOutTensor(0), p.OutputFloats());
    }
    uint64_t GetTilingSize(const LaunchParam&) const override { return sizeof(FftC2CRowLayout); }
    Status InitImpl(const LaunchParam& launch) override
    {
        ASDSIP_CHECK(CanSupport(launch), "Unsupported C2C row layout", return Status::FailStatus(ERROR_INVALID_VALUE));
        const auto& p = AnyCast<FftC2CRowLayout>(launch.GetParam());
        const auto cores = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR);
        ASDSIP_CHECK(cores > 0 && kernelInfo_.GetTilingHostAddr(), "Missing C2C row layout AIV or tiling",
                     return Status::FailStatus(ERROR_INVALID_VALUE));
        *reinterpret_cast<FftC2CRowLayout*>(kernelInfo_.GetTilingHostAddr()) = p;
        // Pack and Unpack have the same useful payload, independent of row padding.
        constexpr int floatsPerBlock = 256;
        const int64_t payload = std::min(p.InputFloats(), p.OutputFloats());
        const int64_t blocks = (payload - 1) / floatsPerBlock + 1;
        kernelInfo_.SetBlockDim(std::min<int64_t>(cores, blocks));
        kernelInfo_.SetTilingId(0);
        kernelInfo_.SetLocalMemorySize(0);
        kernelInfo_.GetScratchSizes() = {0};
        return Status::OkStatus();
    }
};
REG_OPERATION(FftC2CRowLayoutOperation);
REG_KERNEL_BASE(FftC2CRowLayoutKernel);
} // namespace AsdSip
