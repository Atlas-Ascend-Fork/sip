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

namespace fft_chirp {
// Ptr preserves the caller's address space for both GM and UB transforms.
struct Complex {
    float re, im;
};

template <class Ptr>
__simt_callee__ inline Complex Load(Ptr input, int i)
{
    return {input[2 * i], input[2 * i + 1]};
}

__simt_callee__ inline Complex Multiply(Complex a, Complex b)
{
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

__simt_callee__ inline Complex Conjugate(Complex v) { return {v.re, -v.im}; }

// For Bluestein, undo the chirp and the unnormalized inverse FFT on demand.
// Ordinary real transforms already have their packed spectrum in input.
template <class Ptr>
__simt_callee__ inline Complex ReadBin(Ptr input, Ptr coeff, int k, int length)
{
    const Complex x = Load(input, k);
    if (!length)
        return x;
    const Complex v = Multiply(x, Load(coeff, k));
    const float scale = 1.f / length;
    return {v.re * scale, v.im * scale};
}

// Split the FFT of the adjacent even/odd samples into the Hermitian half spectrum.
template <class Ptr>
__simt_callee__ inline Complex EmitBin(Ptr input, Ptr coeff, int k, int n, int inner, int length)
{
    if (n & 1) {
        const Complex v = ReadBin(input, coeff, k, length);
        return {v.re, k == 0 ? 0.f : v.im};
    }
    if (k == 0 || k == inner) {
        const Complex dc = ReadBin(input, coeff, 0, length);
        return {k == 0 ? dc.re + dc.im : dc.re - dc.im, 0.f};
    }
    const Complex a = ReadBin(input, coeff, k, length);
    const Complex b = Conjugate(ReadBin(input, coeff, inner - k, length));
    const Complex root = Load(coeff, length ? inner + k : k);
    // Preserve the forward boundary's overflow guard for both the grouped
    // transform and the fused Bluestein output.
    constexpr float limit = __FLT_MAX__ / 8.0f;
    const bool large = a.re > limit || a.re < -limit || a.im > limit || a.im < -limit || b.re > limit ||
                       b.re < -limit || b.im > limit || b.im < -limit;
    const float scale = large ? 0.125f : 1.0f;
    const float factor = large ? 4.0f : 0.5f;
    const Complex x{a.re * scale, a.im * scale}, y{b.re * scale, b.im * scale};
    const Complex t = Multiply(root, {x.re - y.re, x.im - y.im});
    return {factor * (x.re + y.re + t.im), factor * (x.im + y.im - t.re)};
}

template <class Ptr>
__simt_callee__ inline Complex ExpandBin(Ptr input, Ptr roots, int k, int n, int inner)
{
    if (n & 1) {
        if (k == 0)
            return {input[0], 0.f};
        return k <= n / 2 ? Load(input, k) : Conjugate(Load(input, n - k));
    }
    if (k == 0)
        return {input[0] + input[2 * inner], input[0] - input[2 * inner]};
    const Complex u = Load(input, k), v = Conjugate(Load(input, inner - k));
    const Complex t = Multiply(Conjugate(Load(roots, k)), {u.re - v.re, u.im - v.im});
    // Twice the packed spectrum supplies the public N-point inverse normalization.
    return {u.re + v.re - t.im, u.im + v.im + t.re};
}
} // namespace fft_chirp
