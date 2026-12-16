/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
namespace fft_mixed {
// Enumerate every independent butterfly in a row. At prev=1 all twiddles
// equal one; each SIMD lane processes one complete radix-7 butterfly.
__simd_callee__ inline void Radix7FirstRow(__ubuf__ float* src, __ubuf__ float* dst, uint32_t size, bool inverse)
{
    using namespace AscendC;
    const uint32_t part = size / 7U;
    const float sign = inverse ? 1.0f : -1.0f;
    for (uint32_t first = 0; first < part; first += 64) {
        uint32_t count = part - first < 64U ? part - first : 64U;
        Reg::MaskReg mask = Reg::UpdateMask<float>(count);
        Reg::RegTensor<uint32_t> task, index, memoryIndex, outputBase;
        Reg::RegTensor<float> zr, zi, ar, ai, br, bi, tmp, er, ei, orr, oi;
        Reg::Arange<int32_t>(reinterpret_cast<Reg::RegTensor<int32_t>&>(task), int32_t(first));
        Reg::Muls(outputBase, task, uint32_t{14}, mask);
        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 0U, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(zr, src, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(zi, src, memoryIndex, mask);

        Reg::RegTensor<float> s1r, s1i, d1r, d1i;
        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 1U * part, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(ar, src, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(ai, src, memoryIndex, mask);

        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 6U * part, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(br, src, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(bi, src, memoryIndex, mask);

        Reg::Add(s1r, ar, br, mask);
        Reg::Add(s1i, ai, bi, mask);
        Reg::Sub(d1r, ar, br, mask);
        Reg::Sub(d1i, ai, bi, mask);
        Reg::RegTensor<float> s2r, s2i, d2r, d2i;
        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 2U * part, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(ar, src, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(ai, src, memoryIndex, mask);

        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 5U * part, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(br, src, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(bi, src, memoryIndex, mask);

        Reg::Add(s2r, ar, br, mask);
        Reg::Add(s2i, ai, bi, mask);
        Reg::Sub(d2r, ar, br, mask);
        Reg::Sub(d2i, ai, bi, mask);
        Reg::RegTensor<float> s3r, s3i, d3r, d3i;
        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 3U * part, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(ar, src, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(ai, src, memoryIndex, mask);

        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 4U * part, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(br, src, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Gather(bi, src, memoryIndex, mask);

        Reg::Add(s3r, ar, br, mask);
        Reg::Add(s3i, ai, bi, mask);
        Reg::Sub(d3r, ar, br, mask);
        Reg::Sub(d3i, ai, bi, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Add(er, er, s1r, mask);
        Reg::Add(ei, ei, s1i, mask);
        Reg::Add(er, er, s2r, mask);
        Reg::Add(ei, ei, s2i, mask);
        Reg::Add(er, er, s3r, mask);
        Reg::Add(ei, ei, s3i, mask);
        Reg::Adds(index, outputBase, 2U * 0U, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, er, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ei, memoryIndex, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Muls(tmp, s1r, 0.62348980185873359f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s1i, 0.62348980185873359f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(orr, d1r, sign * 0.7818314824680298f, mask);
        Reg::Muls(oi, d1i, sign * 0.7818314824680298f, mask);
        Reg::Muls(tmp, s2r, -0.22252093395631434f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s2i, -0.22252093395631434f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d2r, sign * 0.97492791218182362f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d2i, sign * 0.97492791218182362f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Muls(tmp, s3r, -0.90096886790241903f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s3i, -0.90096886790241903f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d3r, sign * 0.43388373911755823f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d3i, sign * 0.43388373911755823f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Sub(ar, er, oi, mask);
        Reg::Add(ai, ei, orr, mask);
        Reg::Adds(index, outputBase, 2U * 1U, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ar, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ai, memoryIndex, mask);
        Reg::Add(ar, er, oi, mask);
        Reg::Sub(ai, ei, orr, mask);
        Reg::Adds(index, outputBase, 2U * 6U, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ar, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ai, memoryIndex, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Muls(tmp, s1r, -0.22252093395631434f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s1i, -0.22252093395631434f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(orr, d1r, sign * 0.97492791218182362f, mask);
        Reg::Muls(oi, d1i, sign * 0.97492791218182362f, mask);
        Reg::Muls(tmp, s2r, -0.90096886790241915f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s2i, -0.90096886790241915f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d2r, sign * -0.43388373911755801f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d2i, sign * -0.43388373911755801f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Muls(tmp, s3r, 0.62348980185873337f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s3i, 0.62348980185873337f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d3r, sign * -0.78183148246802991f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d3i, sign * -0.78183148246802991f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Sub(ar, er, oi, mask);
        Reg::Add(ai, ei, orr, mask);
        Reg::Adds(index, outputBase, 2U * 2U, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ar, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ai, memoryIndex, mask);
        Reg::Add(ar, er, oi, mask);
        Reg::Sub(ai, ei, orr, mask);
        Reg::Adds(index, outputBase, 2U * 5U, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ar, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ai, memoryIndex, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Muls(tmp, s1r, -0.90096886790241903f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s1i, -0.90096886790241903f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(orr, d1r, sign * 0.43388373911755823f, mask);
        Reg::Muls(oi, d1i, sign * 0.43388373911755823f, mask);
        Reg::Muls(tmp, s2r, 0.62348980185873337f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s2i, 0.62348980185873337f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d2r, sign * -0.78183148246802991f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d2i, sign * -0.78183148246802991f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Muls(tmp, s3r, -0.22252093395631409f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s3i, -0.22252093395631409f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d3r, sign * 0.97492791218182373f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d3i, sign * 0.97492791218182373f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Sub(ar, er, oi, mask);
        Reg::Add(ai, ei, orr, mask);
        Reg::Adds(index, outputBase, 2U * 3U, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ar, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ai, memoryIndex, mask);
        Reg::Add(ar, er, oi, mask);
        Reg::Sub(ai, ei, orr, mask);
        Reg::Adds(index, outputBase, 2U * 4U, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ar, memoryIndex, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Adds(memoryIndex, index, 0U, mask);
        Reg::Scatter(dst, ai, memoryIndex, mask);
    }
}
__no_simd_vf_fusion__ __simd_vf__ inline void TileRadix7First(__ubuf__ float* src, __ubuf__ float* dst, uint32_t size,
                                                              bool inverse, uint32_t rows, uint32_t rowStride)
{
    for (uint32_t row = 0; row < rows; ++row)
        Radix7FirstRow(src + row * rowStride, dst + row * rowStride, size, inverse);
}
} // namespace fft_mixed
