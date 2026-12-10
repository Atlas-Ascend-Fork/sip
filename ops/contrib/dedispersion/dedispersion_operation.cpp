/**
 * Copyright (c) 2026 zjianting1 All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <mki/base/operation_base.h>
#include <mki_loader/op_register.h>
#include <mki/utils/SVector/SVector.h>
#include <utils/op_desc.h>
#include "utils/assert.h"
#include "log/log.h"
#include "dedispersion.h"

namespace AsdSip {
using namespace Mki;

constexpr int64_t INPUT_DIM = 3;  // data, freq, dm
constexpr int64_t OUTPUT_DIM = 1; // out

class DedispersionOperation : public OperationBase {
public:
    explicit DedispersionOperation(const std::string& opName) noexcept : OperationBase(opName) {}

    Kernel* GetBestKernel(const LaunchParam& launchParam) const override
    {
        ASDSIP_CHECK(IsConsistent(launchParam), "Failed to check consistent", return nullptr);
        return GetKernelByName("DedispersionKernel");
    }

    int64_t GetInputNum(const Any& specificParam) const override
    {
        ASDSIP_CHECK(specificParam.Type() == typeid(OpParam::Dedispersion), "OpParam is invalid", return 0);
        return INPUT_DIM;
    }

    int64_t GetOutputNum(const Any& specificParam) const override
    {
        ASDSIP_CHECK(specificParam.Type() == typeid(OpParam::Dedispersion), "OpParam is invalid", return 0);
        return OUTPUT_DIM;
    }

protected:
    Status InferShapeImpl(const LaunchParam& launchParam, SVector<Tensor>& outTensors) const override
    {
        ASDSIP_CHECK(launchParam.GetParam().Type() == typeid(OpParam::Dedispersion), "Dedispersion OpParam is invalid",
                     return Status::FailStatus(ERROR_INVALID_VALUE));

        // out: (nDm, nT), 由 data 的 nT 与 dm 的长度决定
        const Tensor& dataTensor = launchParam.GetInTensor(0);
        ASDSIP_CHECK(dataTensor.desc.dims.size() == 2, "Dedispersion: data must be 2-D (nF, nT)",
                     return Status::FailStatus(ERROR_INVALID_VALUE));
        outTensors[0].desc.dtype = launchParam.GetOutTensor(0).desc.dtype;
        outTensors[0].desc.format = launchParam.GetOutTensor(0).desc.format;
        outTensors[0].desc.dims = SVector<int64_t>{launchParam.GetInTensor(1).Numel(), dataTensor.desc.dims[1]};

        return Status::OkStatus();
    }
};
REG_OPERATION(DedispersionOperation);
} // namespace AsdSip
