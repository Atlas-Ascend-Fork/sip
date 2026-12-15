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
 * Torch API for asdIfftShift.
 *
 * Inverse of asdFftShift, shifts the zero-frequency component of batched
 * complex slices back to the corner of each slice (aligned with the reference
 * CUDA ifftShiftScaleBatch2DKernel):
 * NOTE: the current version supports 2D slices (row x col) only; support for
 * other dimensions will be added in a later release.
 *   output[s][(r + row / 2) % row][(c + col / 2) % col] = scale * input[s][r][c]
 * For even dimensions the permutations coincide with fft_shift; for odd
 * dimensions the shifts differ by one. `scale` folds an element-wise output
 * multiplier (float32 arithmetic) into the pass, e.g. 1 / (row * col) for the
 * inverse FFT normalization; 1.0 leaves the values bit-exact unchanged.
 *
 * Python interface:
 *   ifft_shift(input, row, col, batch, dist=0, scale=1.0) -> Tensor
 *   ifft_shift(input_3d) -> Tensor  (auto-infer from [batch, row, col])
 */
at::Tensor asdIfftShift(const at::Tensor& input, int64_t row, int64_t col, int64_t batch, int64_t dist, double scale)
{
    c10_npu::NPUGuard guard(input.device());

    TORCH_CHECK(input.scalar_type() == at::kComplexFloat, "asd_ifft_shift: input must be complex64, got ",
                input.scalar_type());
    TORCH_CHECK(row > 0 && col > 0 && batch > 0, "asd_ifft_shift: row/col/batch must be positive, got row=", row,
                " col=", col, " batch=", batch);
    // 显式 row/col/batch 预校验溢出防护（issue #817，与 asd_fft_shift 同步对齐
    // core/fft/fftshift.cpp issue #354 除法式口径）：distVal 默认值与 requiredInNum
    // 乘加均改为无溢出比较形式，极端输入在 PTA 层即拒绝，避免有符号溢出 UB 导致
    // 校验在回绕值上比较而失效
    TORCH_CHECK(row <= std::numeric_limits<int64_t>::max() / col,
                "asd_ifft_shift: row * col overflows int64, got row=", row, " col=", col);
    int64_t sliceSize = row * col;
    int64_t distVal = (dist > 0) ? dist : sliceSize;
    TORCH_CHECK(distVal >= sliceSize, "asd_ifft_shift: dist (", distVal, ") must be >= row * col (", sliceSize, ")");
    if (batch > 1) {
        TORCH_CHECK(batch - 1 <= std::numeric_limits<int64_t>::max() / distVal, "asd_ifft_shift: (batch - 1) * dist (",
                    distVal, ") overflows int64, got batch=", batch);
        TORCH_CHECK((batch - 1) * distVal <= std::numeric_limits<int64_t>::max() - sliceSize,
                    "asd_ifft_shift: required input elements overflow int64, got batch=", batch, " dist=", distVal);
    }
    int64_t requiredInNum = (batch - 1) * distVal + sliceSize;
    TORCH_CHECK(input.numel() >= requiredInNum, "asd_ifft_shift: input needs at least ", requiredInNum,
                " elements, got ", input.numel());
    // 3D 输入须与显式 row/col/batch 一致（issue #373，与 asd_fft_shift 同步对齐）：
    // numel 恰好凑够 requiredInNum 时旧逻辑静默错解连续内存并返回垃圾结果；
    // 1D 扁平输入为显式模式设计用途，保持 numel 下限语义
    if (input.dim() == sip_pta::DIM_3) {
        TORCH_CHECK(batch == input.size(0) && row == input.size(1) && col == input.size(2),
                    "asd_ifft_shift: 3D input shape [", input.size(0), ", ", input.size(1), ", ", input.size(2),
                    "] must match explicit batch=", batch, " row=", row, " col=", col);
    }

    at::Tensor output = at::empty({batch, row, col}, input.options());

    auto sip_stream = c10_npu::getCurrentNPUStream().stream(false);
    aclTensor* acl_in = CreateAclTensorFromAtTensor(input);
    aclTensor* acl_out = CreateAclTensorFromAtTensor(output);
    void* workspace_addr = nullptr;
    EXEC_FUNC(AsdSip::asdIfftShift, row, col, batch, distVal, scale, acl_in, acl_out, sip_stream, workspace_addr);
    return output;
}

// Convenience overload: infer row/col/batch from a [batch, row, col] tensor.
at::Tensor asdIfftShiftAuto(const at::Tensor& input)
{
    auto inShape = input.sizes();
    TORCH_CHECK(inShape.size() == sip_pta::DIM_3,
                "asd_ifft_shift: auto mode expects a 3D [batch, row, col] tensor, got ", inShape.size(), " dimensions");
    return asdIfftShift(input, inShape[sip_pta::DIM_1], inShape[sip_pta::DIM_2], inShape[0], 0, 1.0);
}

TORCH_LIBRARY_FRAGMENT(torch_sip, m)
{
    m.def("asd_ifft_shift(Tensor input, int row, int col, int batch, int dist=0, float scale=1.0) -> Tensor");
    m.def("asd_ifft_shift_auto(Tensor input) -> Tensor");
}
TORCH_LIBRARY_IMPL(torch_sip, PrivateUse1, m)
{
    m.impl("asd_ifft_shift", &asdIfftShift);
    m.impl("asd_ifft_shift_auto", &asdIfftShiftAuto);
}
} // namespace sip_pta
