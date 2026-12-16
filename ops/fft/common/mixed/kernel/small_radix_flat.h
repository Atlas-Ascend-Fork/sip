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
// First radix-3 stage: each lane owns one butterfly and all twiddles are one.
__simd_callee__ inline void Radix3FirstRow(__ubuf__ float* src, __ubuf__ float* dst, uint32_t size, bool inverse)
{
    using namespace AscendC;
    const uint32_t part = size / 3U;
    const float sine = inverse ? 0.8660254037844386f : -0.8660254037844386f;
    for (uint32_t first = 0; first < part; first += 64U) {
        uint32_t active = part - first < 64U ? part - first : 64U;
        Reg::MaskReg mask = Reg::UpdateMask<float>(active);
        Reg::RegTensor<uint32_t> task, index;
        Reg::RegTensor<float> ar, ai, br, bi, cr, ci, wr, wi;
        Reg::Arange<int32_t>(reinterpret_cast<Reg::RegTensor<int32_t>&>(task), int32_t(first));
        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Gather(ar, src, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(ai, src, index, mask);
        Reg::Adds(index, index, 2U * part - 1U, mask);
        Reg::Gather(br, src, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(bi, src, index, mask);
        Reg::Adds(index, index, 2U * part - 1U, mask);
        Reg::Gather(cr, src, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(ci, src, index, mask);
        // wr/wi = b+c; cr/ci = sin(2*pi/3)*(b-c).
        Reg::Add(wr, br, cr, mask);
        Reg::Add(wi, bi, ci, mask);
        Reg::Sub(cr, br, cr, mask);
        Reg::Sub(ci, bi, ci, mask);
        Reg::Muls(cr, cr, sine, mask);
        Reg::Muls(ci, ci, sine, mask);
        Reg::Add(br, ar, wr, mask);
        Reg::Add(bi, ai, wi, mask);
        Reg::Muls(wr, wr, -0.5f, mask);
        Reg::Muls(wi, wi, -0.5f, mask);
        Reg::Add(ar, ar, wr, mask);
        Reg::Add(ai, ai, wi, mask);
        Reg::Muls(index, task, uint32_t{6}, mask);
        Reg::Scatter(dst, br, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(dst, bi, index, mask);
        Reg::Sub(br, ar, ci, mask);
        Reg::Add(bi, ai, cr, mask);
        Reg::Adds(index, index, 1U, mask);
        Reg::Scatter(dst, br, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(dst, bi, index, mask);
        Reg::Add(br, ar, ci, mask);
        Reg::Sub(bi, ai, cr, mask);
        Reg::Adds(index, index, 1U, mask);
        Reg::Scatter(dst, br, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(dst, bi, index, mask);
    }
}
__no_simd_vf_fusion__ __simd_vf__ inline void TileRadix3First(__ubuf__ float* src, __ubuf__ float* dst, uint32_t size,
                                                              bool inverse, uint32_t rows, uint32_t stride)
{
    for (uint32_t row = 0; row < rows; ++row)
        Radix3FirstRow(src + row * stride, dst + row * stride, size, inverse);
}
// First radix-5 stage: group independent butterflies into 64 lanes.
__simd_callee__ inline void Radix5FirstRow(__ubuf__ float* src, __ubuf__ float* dst, uint32_t size, bool inverse)
{
    using namespace AscendC;
    const uint32_t part = size / 5U;
    const float sign = inverse ? 1.0f : -1.0f;
    for (uint32_t first = 0; first < part; first += 64U) {
        uint32_t active = part - first < 64U ? part - first : 64U;
        Reg::MaskReg mask = Reg::UpdateMask<float>(active);
        Reg::RegTensor<uint32_t> task, index;
        Reg::RegTensor<float> zr, zi, ar, ai, br, bi, tmp;
        Reg::RegTensor<float> er, ei, orr, oi;
        Reg::Arange<int32_t>(reinterpret_cast<Reg::RegTensor<int32_t>&>(task), int32_t(first));
        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Gather(zr, src, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(zi, src, index, mask);

        Reg::RegTensor<float> s1r, s1i, d1r, d1i;
        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 1U * part, mask);
        Reg::Gather(ar, src, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(ai, src, index, mask);

        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 4U * part, mask);
        Reg::Gather(br, src, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(bi, src, index, mask);

        Reg::Add(s1r, ar, br, mask);
        Reg::Add(s1i, ai, bi, mask);
        Reg::Sub(d1r, ar, br, mask);
        Reg::Sub(d1i, ai, bi, mask);
        Reg::RegTensor<float> s2r, s2i, d2r, d2i;
        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 2U * part, mask);
        Reg::Gather(ar, src, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(ai, src, index, mask);

        Reg::Muls(index, task, uint32_t{2}, mask);
        Reg::Adds(index, index, 2U * 3U * part, mask);
        Reg::Gather(br, src, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(bi, src, index, mask);

        Reg::Add(s2r, ar, br, mask);
        Reg::Add(s2i, ai, bi, mask);
        Reg::Sub(d2r, ar, br, mask);
        Reg::Sub(d2i, ai, bi, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Add(er, er, s1r, mask);
        Reg::Add(ei, ei, s1i, mask);
        Reg::Add(er, er, s2r, mask);
        Reg::Add(ei, ei, s2i, mask);
        Reg::Muls(index, task, uint32_t{10}, mask);
        Reg::Adds(index, index, 2U * 0U, mask);
        Reg::Scatter(dst, er, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(dst, ei, index, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Muls(tmp, s1r, 0.30901699437494745f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s1i, 0.30901699437494745f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(orr, d1r, sign * 0.95105651629515353f, mask);
        Reg::Muls(oi, d1i, sign * 0.95105651629515353f, mask);
        Reg::Muls(tmp, s2r, -0.80901699437494734f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s2i, -0.80901699437494734f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d2r, sign * 0.58778525229247325f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d2i, sign * 0.58778525229247325f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Sub(ar, er, oi, mask);
        Reg::Add(ai, ei, orr, mask);
        Reg::Muls(index, task, uint32_t{10}, mask);
        Reg::Adds(index, index, 2U * 1U, mask);
        Reg::Scatter(dst, ar, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(dst, ai, index, mask);
        Reg::Add(ar, er, oi, mask);
        Reg::Sub(ai, ei, orr, mask);
        Reg::Muls(index, task, uint32_t{10}, mask);
        Reg::Adds(index, index, 2U * 4U, mask);
        Reg::Scatter(dst, ar, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(dst, ai, index, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Muls(tmp, s1r, -0.80901699437494734f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s1i, -0.80901699437494734f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(orr, d1r, sign * 0.58778525229247325f, mask);
        Reg::Muls(oi, d1i, sign * 0.58778525229247325f, mask);
        Reg::Muls(tmp, s2r, 0.30901699437494723f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s2i, 0.30901699437494723f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d2r, sign * -0.95105651629515364f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d2i, sign * -0.95105651629515364f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Sub(ar, er, oi, mask);
        Reg::Add(ai, ei, orr, mask);
        Reg::Muls(index, task, uint32_t{10}, mask);
        Reg::Adds(index, index, 2U * 2U, mask);
        Reg::Scatter(dst, ar, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(dst, ai, index, mask);
        Reg::Add(ar, er, oi, mask);
        Reg::Sub(ai, ei, orr, mask);
        Reg::Muls(index, task, uint32_t{10}, mask);
        Reg::Adds(index, index, 2U * 3U, mask);
        Reg::Scatter(dst, ar, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(dst, ai, index, mask);
    }
}
__no_simd_vf_fusion__ __simd_vf__ inline void TileRadix5First(__ubuf__ float* src, __ubuf__ float* dst, uint32_t size,
                                                              bool inverse, uint32_t rows, uint32_t stride)
{
    for (uint32_t row = 0; row < rows; ++row)
        Radix5FirstRow(src + row * stride, dst + row * stride, size, inverse);
}
// Whole groups share a SIMD vector. Relative addresses are in float elements.
template <uint32_t Radix>
__simd_callee__ inline void PackedGroupIndices(uint32_t prev, AscendC::Reg::MaskReg& full,
                                               AscendC::Reg::RegTensor<uint32_t>& j,
                                               AscendC::Reg::RegTensor<uint32_t>& inputIndex,
                                               AscendC::Reg::RegTensor<uint32_t>& outputIndex)
{
    using namespace AscendC;
    Reg::RegTensor<uint32_t> lane, index;
    Reg::Arange<int32_t>(reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), 0);
    // Exact for lane < 64 and prev <= 32.
    Reg::Muls(j, lane, (65536U + prev - 1U) / prev, full);
    Reg::ShiftRights<uint32_t, int16_t>(j, j, 16, full);
    Reg::Muls(j, j, prev, full);
    Reg::Sub(j, lane, j, full);
    Reg::Muls(inputIndex, lane, 2U, full);
    Reg::Muls(outputIndex, lane, (2U * Radix), full);
    Reg::Muls(index, j, (2U * (Radix - 1U)), full);
    Reg::Sub(outputIndex, outputIndex, index, full);
}
__simd_callee__ inline void Radix3PackedRow(__ubuf__ float* src, __ubuf__ float* dst, __ubuf__ float* roots,
                                            uint32_t size, uint32_t rootN, uint32_t prev, bool inverse)
{
    using namespace AscendC;
    const uint32_t part = size / 3U, step = rootN / (3U * prev);
    const float sine = inverse ? 0.8660254037844386f : -0.8660254037844386f;
    // Pack whole groups without padding. Each wave starts at j=0, so the
    // same lane uses the same twiddles and relative addresses in every wave.
    const uint32_t wave = (64U / prev) * prev;
    uint32_t active = part < wave ? part : wave;
    Reg::MaskReg full = Reg::UpdateMask<float>(active);
    Reg::RegTensor<uint32_t> j, inputIndex, outputIndex, index;
    PackedGroupIndices<3>(prev, full, j, inputIndex, outputIndex);
    Reg::RegTensor<float> w1r, w1i, w2r, w2i;
    Reg::RegTensor<uint32_t> coeffIndex;
    Reg::Muls(coeffIndex, j, 2U * step, full);
    Reg::Gather(w1r, roots, coeffIndex, full);
    Reg::Adds(index, coeffIndex, 1U, full);
    Reg::Gather(w1i, roots, index, full);
    Reg::Muls(coeffIndex, coeffIndex, 2U, full);
    Reg::Gather(w2r, roots, coeffIndex, full);
    Reg::Adds(index, coeffIndex, 1U, full);
    Reg::Gather(w2i, roots, index, full);
    for (uint32_t first = 0; first < part; first += wave) {
        uint32_t count = part - first < wave ? part - first : wave;
        Reg::MaskReg mask = Reg::UpdateMask<float>(count);
        auto* source = src + 2U * first;
        auto* destination = dst + 6U * first;
        Reg::RegTensor<float> ar, ai, br, bi, cr, ci, wr, wi, temp, real;
        Reg::Gather(ar, source, inputIndex, mask);
        Reg::Adds(index, inputIndex, uint32_t{1}, mask);
        Reg::Gather(ai, source, index, mask);
        Reg::Adds(index, index, 2U * part - 1U, mask);
        Reg::Gather(br, source, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(bi, source, index, mask);
        Reg::Adds(index, index, 2U * part - 1U, mask);
        Reg::Gather(cr, source, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(ci, source, index, mask);

        Reg::Adds(wr, w1r, 0.0f, mask);
        Reg::Adds(wi, w1i, 0.0f, mask);
        Reg::Mul(real, br, wr, mask);
        Reg::Mul(temp, bi, wi, mask);
        Reg::Sub(real, real, temp, mask);
        Reg::Mul(temp, br, wi, mask);
        Reg::Mul(bi, bi, wr, mask);
        Reg::Add(bi, bi, temp, mask);
        Reg::Adds(br, real, 0.0f, mask);
        Reg::Adds(wr, w2r, 0.0f, mask);
        Reg::Adds(wi, w2i, 0.0f, mask);
        Reg::Mul(real, cr, wr, mask);
        Reg::Mul(temp, ci, wi, mask);
        Reg::Sub(real, real, temp, mask);
        Reg::Mul(temp, cr, wi, mask);
        Reg::Mul(ci, ci, wr, mask);
        Reg::Add(ci, ci, temp, mask);
        Reg::Adds(cr, real, 0.0f, mask);

        // wr/wi = b+c; cr/ci = sin(2*pi/3)*(b-c).
        Reg::Add(wr, br, cr, mask);
        Reg::Add(wi, bi, ci, mask);
        Reg::Sub(cr, br, cr, mask);
        Reg::Sub(ci, bi, ci, mask);
        Reg::Muls(cr, cr, sine, mask);
        Reg::Muls(ci, ci, sine, mask);
        Reg::Add(br, ar, wr, mask);
        Reg::Add(bi, ai, wi, mask);
        Reg::Muls(wr, wr, -0.5f, mask);
        Reg::Muls(wi, wi, -0.5f, mask);
        Reg::Add(ar, ar, wr, mask);
        Reg::Add(ai, ai, wi, mask);
        Reg::Scatter(destination, br, outputIndex, mask);
        Reg::Adds(index, outputIndex, uint32_t{1}, mask);
        Reg::Scatter(destination, bi, index, mask);
        Reg::Sub(br, ar, ci, mask);
        Reg::Add(bi, ai, cr, mask);
        Reg::Adds(index, index, 2U * prev - 1U, mask);
        Reg::Scatter(destination, br, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(destination, bi, index, mask);
        Reg::Add(br, ar, ci, mask);
        Reg::Sub(bi, ai, cr, mask);
        Reg::Adds(index, index, 2U * prev - 1U, mask);
        Reg::Scatter(destination, br, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(destination, bi, index, mask);
    }
}
__no_simd_vf_fusion__ __simd_vf__ inline void TileRadix3Packed(__ubuf__ float* src, __ubuf__ float* dst,
                                                               __ubuf__ float* roots, uint32_t size, uint32_t rootN,
                                                               uint32_t prev, bool inverse, uint32_t rows,
                                                               uint32_t stride)
{
    for (uint32_t row = 0; row < rows; ++row)
        Radix3PackedRow(src + row * stride, dst + row * stride, roots, size, rootN, prev, inverse);
}
__simd_callee__ inline void Radix5PackedRow(__ubuf__ float* src, __ubuf__ float* dst, __ubuf__ float* roots,
                                            uint32_t size, uint32_t rootN, uint32_t prev, bool inverse)
{
    using namespace AscendC;
    const uint32_t part = size / 5U, step = rootN / (5U * prev);
    const float sign = inverse ? 1.0f : -1.0f;
    const uint32_t wave = (64U / prev) * prev;
    uint32_t active = part < wave ? part : wave;
    Reg::MaskReg full = Reg::UpdateMask<float>(active);
    Reg::RegTensor<uint32_t> j, inputIndex, outputIndex, index;
    PackedGroupIndices<5>(prev, full, j, inputIndex, outputIndex);
    Reg::RegTensor<float> w1r, w1i, w2r, w2i, w3r, w3i, w4r, w4i;
    Reg::Muls(index, j, 2U * step, full);
    Reg::Gather(w1r, roots, index, full);
    Reg::Adds(index, index, 1U, full);
    Reg::Gather(w1i, roots, index, full);
    Reg::Muls(index, j, 4U * step, full);
    Reg::Gather(w2r, roots, index, full);
    Reg::Adds(index, index, 1U, full);
    Reg::Gather(w2i, roots, index, full);
    Reg::Muls(index, j, 6U * step, full);
    Reg::Gather(w3r, roots, index, full);
    Reg::Adds(index, index, 1U, full);
    Reg::Gather(w3i, roots, index, full);
    Reg::Muls(index, j, 8U * step, full);
    Reg::Gather(w4r, roots, index, full);
    Reg::Adds(index, index, 1U, full);
    Reg::Gather(w4i, roots, index, full);
    for (uint32_t first = 0; first < part; first += wave) {
        uint32_t count = part - first < wave ? part - first : wave;
        Reg::MaskReg mask = Reg::UpdateMask<float>(count);
        auto* source = src + 2U * first;
        auto* destination = dst + 10U * first;
        Reg::RegTensor<float> zr, zi, ar, ai, br, bi, tmp, real;
        Reg::RegTensor<float> er, ei, orr, oi;
        Reg::Gather(zr, source, inputIndex, mask);
        Reg::Adds(index, inputIndex, uint32_t{1}, mask);
        Reg::Gather(zi, source, index, mask);

        Reg::RegTensor<float> s1r, s1i, d1r, d1i;
        Reg::Adds(index, inputIndex, 2U * part, mask);
        Reg::Gather(ar, source, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(ai, source, index, mask);
        Reg::Mul(real, ar, w1r, mask);
        Reg::Mul(tmp, ai, w1i, mask);
        Reg::Sub(real, real, tmp, mask);
        Reg::Mul(tmp, ar, w1i, mask);
        Reg::Mul(ai, ai, w1r, mask);
        Reg::Add(ai, ai, tmp, mask);
        Reg::Adds(ar, real, 0.0f, mask);

        Reg::Adds(index, inputIndex, 8U * part, mask);
        Reg::Gather(br, source, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(bi, source, index, mask);
        Reg::Mul(real, br, w4r, mask);
        Reg::Mul(tmp, bi, w4i, mask);
        Reg::Sub(real, real, tmp, mask);
        Reg::Mul(tmp, br, w4i, mask);
        Reg::Mul(bi, bi, w4r, mask);
        Reg::Add(bi, bi, tmp, mask);
        Reg::Adds(br, real, 0.0f, mask);

        Reg::Add(s1r, ar, br, mask);
        Reg::Add(s1i, ai, bi, mask);
        Reg::Sub(d1r, ar, br, mask);
        Reg::Sub(d1i, ai, bi, mask);
        Reg::RegTensor<float> s2r, s2i, d2r, d2i;
        Reg::Adds(index, inputIndex, 4U * part, mask);
        Reg::Gather(ar, source, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(ai, source, index, mask);
        Reg::Mul(real, ar, w2r, mask);
        Reg::Mul(tmp, ai, w2i, mask);
        Reg::Sub(real, real, tmp, mask);
        Reg::Mul(tmp, ar, w2i, mask);
        Reg::Mul(ai, ai, w2r, mask);
        Reg::Add(ai, ai, tmp, mask);
        Reg::Adds(ar, real, 0.0f, mask);

        Reg::Adds(index, inputIndex, 6U * part, mask);
        Reg::Gather(br, source, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Gather(bi, source, index, mask);
        Reg::Mul(real, br, w3r, mask);
        Reg::Mul(tmp, bi, w3i, mask);
        Reg::Sub(real, real, tmp, mask);
        Reg::Mul(tmp, br, w3i, mask);
        Reg::Mul(bi, bi, w3r, mask);
        Reg::Add(bi, bi, tmp, mask);
        Reg::Adds(br, real, 0.0f, mask);

        Reg::Add(s2r, ar, br, mask);
        Reg::Add(s2i, ai, bi, mask);
        Reg::Sub(d2r, ar, br, mask);
        Reg::Sub(d2i, ai, bi, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Add(er, er, s1r, mask);
        Reg::Add(ei, ei, s1i, mask);
        Reg::Add(er, er, s2r, mask);
        Reg::Add(ei, ei, s2i, mask);
        Reg::Scatter(destination, er, outputIndex, mask);
        Reg::Adds(index, outputIndex, uint32_t{1}, mask);
        Reg::Scatter(destination, ei, index, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Muls(tmp, s1r, 0.30901699437494745f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s1i, 0.30901699437494745f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(orr, d1r, sign * 0.95105651629515353f, mask);
        Reg::Muls(oi, d1i, sign * 0.95105651629515353f, mask);
        Reg::Muls(tmp, s2r, -0.80901699437494734f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s2i, -0.80901699437494734f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d2r, sign * 0.58778525229247325f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d2i, sign * 0.58778525229247325f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Sub(ar, er, oi, mask);
        Reg::Add(ai, ei, orr, mask);
        Reg::Adds(index, outputIndex, 2U * prev, mask);
        Reg::Scatter(destination, ar, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(destination, ai, index, mask);
        Reg::Add(ar, er, oi, mask);
        Reg::Sub(ai, ei, orr, mask);
        Reg::Adds(index, outputIndex, 8U * prev, mask);
        Reg::Scatter(destination, ar, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(destination, ai, index, mask);
        Reg::Adds(er, zr, 0.0f, mask);
        Reg::Adds(ei, zi, 0.0f, mask);
        Reg::Muls(tmp, s1r, -0.80901699437494734f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s1i, -0.80901699437494734f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(orr, d1r, sign * 0.58778525229247325f, mask);
        Reg::Muls(oi, d1i, sign * 0.58778525229247325f, mask);
        Reg::Muls(tmp, s2r, 0.30901699437494723f, mask);
        Reg::Add(er, er, tmp, mask);
        Reg::Muls(tmp, s2i, 0.30901699437494723f, mask);
        Reg::Add(ei, ei, tmp, mask);
        Reg::Muls(tmp, d2r, sign * -0.95105651629515364f, mask);
        Reg::Add(orr, orr, tmp, mask);
        Reg::Muls(tmp, d2i, sign * -0.95105651629515364f, mask);
        Reg::Add(oi, oi, tmp, mask);
        Reg::Sub(ar, er, oi, mask);
        Reg::Add(ai, ei, orr, mask);
        Reg::Adds(index, outputIndex, 4U * prev, mask);
        Reg::Scatter(destination, ar, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(destination, ai, index, mask);
        Reg::Add(ar, er, oi, mask);
        Reg::Sub(ai, ei, orr, mask);
        Reg::Adds(index, outputIndex, 6U * prev, mask);
        Reg::Scatter(destination, ar, index, mask);
        Reg::Adds(index, index, uint32_t{1}, mask);
        Reg::Scatter(destination, ai, index, mask);
    }
}
__no_simd_vf_fusion__ __simd_vf__ inline void TileRadix5Packed(__ubuf__ float* src, __ubuf__ float* dst,
                                                               __ubuf__ float* roots, uint32_t size, uint32_t rootN,
                                                               uint32_t prev, bool inverse, uint32_t rows,
                                                               uint32_t stride)
{
    for (uint32_t row = 0; row < rows; ++row)
        Radix5PackedRow(src + row * stride, dst + row * stride, roots, size, rootN, prev, inverse);
}
} // namespace fft_mixed
