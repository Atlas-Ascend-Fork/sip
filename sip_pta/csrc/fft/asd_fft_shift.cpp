/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "pytorch_npu_helper.hpp"

#include "fft_api.h"

#include <acl/acl.h>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <tuple>

namespace sip_pta {

/*
 * Torch API for asdFftShift.
 *
 * Shifts the zero-frequency component of batched complex slices to the
 * center of each slice (aligned with the reference CUDA fftShiftBatch2DKernel):
 * NOTE: the current version supports 2D slices (row x col) only; support for
 * other dimensions will be added in a later release.
 *   output[s][(r + (row + 1) / 2) % row][(c + (col + 1) / 2) % col] = input[s][r][c]
 *
 * Python interface:
 *   fft_shift(input, row, col, batch, dist=0) -> Tensor
 *   fft_shift(input_3d) -> Tensor  (auto-infer from [batch, row, col])
 */
at::Tensor asdFftShift(const at::Tensor& input, int64_t row, int64_t col, int64_t batch, int64_t dist)
{
    c10_npu::NPUGuard guard(input.device());

    TORCH_CHECK(input.scalar_type() == at::kComplexFloat, "asd_fft_shift: input must be complex64, got ",
                input.scalar_type());
    TORCH_CHECK(row > 0 && col > 0 && batch > 0, "asd_fft_shift: row/col/batch must be positive, got row=", row,
                " col=", col, " batch=", batch);
    // 显式 row/col/batch 预校验溢出防护（issue #817，对齐 core/fft/fftshift.cpp issue #354
    // 除法式口径）：distVal 默认值与 requiredInNum 乘加均改为无溢出比较形式，极端输入在
    // PTA 层即拒绝，避免有符号溢出 UB 导致校验在回绕值上比较而失效
    TORCH_CHECK(row <= std::numeric_limits<int64_t>::max() / col,
                "asd_fft_shift: row * col overflows int64, got row=", row, " col=", col);
    int64_t sliceSize = row * col;
    int64_t distVal = (dist > 0) ? dist : sliceSize;
    TORCH_CHECK(distVal >= sliceSize, "asd_fft_shift: dist (", distVal, ") must be >= row * col (", sliceSize, ")");
    if (batch > 1) {
        TORCH_CHECK(batch - 1 <= std::numeric_limits<int64_t>::max() / distVal, "asd_fft_shift: (batch - 1) * dist (",
                    distVal, ") overflows int64, got batch=", batch);
        TORCH_CHECK((batch - 1) * distVal <= std::numeric_limits<int64_t>::max() - sliceSize,
                    "asd_fft_shift: required input elements overflow int64, got batch=", batch, " dist=", distVal);
    }
    int64_t requiredInNum = (batch - 1) * distVal + sliceSize;
    TORCH_CHECK(input.numel() >= requiredInNum, "asd_fft_shift: input needs at least ", requiredInNum,
                " elements, got ", input.numel());
    // 3D 输入须与显式 row/col/batch 一致（issue #373）：numel 恰好凑够 requiredInNum
    // 时旧逻辑静默按 batch×row×col、dist 步长错解连续内存并返回垃圾结果；
    // 1D 扁平输入为显式模式设计用途，保持 numel 下限语义
    if (input.dim() == sip_pta::DIM_3) {
        TORCH_CHECK(batch == input.size(0) && row == input.size(1) && col == input.size(2),
                    "asd_fft_shift: 3D input shape [", input.size(0), ", ", input.size(1), ", ", input.size(2),
                    "] must match explicit batch=", batch, " row=", row, " col=", col);
    }

    at::Tensor input_contig = input.is_contiguous() ? input : input.contiguous();
    at::Tensor output = at::empty({batch, row, col}, input_contig.options());

    auto sip_stream = c10_npu::getCurrentNPUStream().stream(false);
    aclTensor* acl_in = CreateAclTensorFromAtTensor(input_contig);
    aclTensor* acl_out = CreateAclTensorFromAtTensor(output);
    void* workspace_addr = nullptr;
    EXEC_FUNC(AsdSip::asdFftShift, row, col, batch, distVal, acl_in, acl_out, sip_stream, workspace_addr);
    return output;
}

// Convenience overload: infer row/col/batch from a [batch, row, col] tensor.
at::Tensor asdFftShiftAuto(const at::Tensor& input)
{
    auto inShape = input.sizes();
    TORCH_CHECK(inShape.size() == sip_pta::DIM_3,
                "asd_fft_shift: auto mode expects a 3D [batch, row, col] tensor, got ", inShape.size(), " dimensions");
    return asdFftShift(input, inShape[sip_pta::DIM_1], inShape[sip_pta::DIM_2], inShape[0], 0);
}

TORCH_LIBRARY_FRAGMENT(torch_sip, m)
{
    m.def("asd_fft_shift(Tensor input, int row, int col, int batch, int dist=0) -> Tensor");
    m.def("asd_fft_shift_auto(Tensor input) -> Tensor");
}
TORCH_LIBRARY_IMPL(torch_sip, PrivateUse1, m)
{
    m.impl("asd_fft_shift", &asdFftShift);
    m.impl("asd_fft_shift_auto", &asdFftShiftAuto);
}
} // namespace sip_pta
