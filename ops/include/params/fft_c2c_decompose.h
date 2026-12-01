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

#include <cstdint>
#include <string>

namespace AsdSip::OpParam {
enum class DecomposePass : int32_t {
    Transpose,
    TwiddleTranspose,
    MergeTwo,
    PadChirp,
    MultiplySpectrum,
    ExtractChirp,
    PackReal,
    EmitHalfSpectrum,
    ExpandHalfSpectrum,
    UnpackReal
};

// Each launch handles one complex64 row. Composite passes use N = factor * inner.
// Bluestein passes use inner as their power-of-two convolution length.
struct FftC2CDecompose {
    DecomposePass pass;
    int32_t n, factor, inner;

    bool RealInput() const { return pass == DecomposePass::PackReal; }
    bool RealOutput() const { return pass == DecomposePass::UnpackReal; }

    bool Valid() const
    {
        // Device indices address interleaved float pairs as 2*j and 2*j+1.
        if (n < 2 || inner < 2 || n > INT32_MAX / 2 || inner > INT32_MAX / 2)
            return false;
        switch (pass) {
            case DecomposePass::Transpose:
            case DecomposePass::TwiddleTranspose:
            case DecomposePass::MergeTwo:
                return factor >= 2 && int64_t(factor) * inner == n && (pass != DecomposePass::MergeTwo || factor == 2);
            case DecomposePass::PadChirp:
            case DecomposePass::MultiplySpectrum:
            case DecomposePass::ExtractChirp:
                return factor == 0 && (inner & (inner - 1)) == 0 && inner >= 2LL * n - 1;
            case DecomposePass::PackReal:
            case DecomposePass::EmitHalfSpectrum:
            case DecomposePass::ExpandHalfSpectrum:
            case DecomposePass::UnpackReal:
                return factor == 0 && n <= (1 << 27) && inner == (n % 2 ? n : n / 2);
        }
        return false;
    }
    int InputLength() const
    {
        if (pass == DecomposePass::ExpandHalfSpectrum)
            return n / 2 + 1;
        if (pass == DecomposePass::EmitHalfSpectrum || RealOutput())
            return inner;
        return pass == DecomposePass::MultiplySpectrum || pass == DecomposePass::ExtractChirp ? inner : n;
    }
    int OutputLength() const
    {
        if (pass == DecomposePass::EmitHalfSpectrum)
            return n / 2 + 1;
        if (RealInput() || pass == DecomposePass::ExpandHalfSpectrum)
            return inner;
        return pass == DecomposePass::MultiplySpectrum || pass == DecomposePass::PadChirp ? inner : n;
    }
    int CoefficientLength() const
    {
        if (pass == DecomposePass::EmitHalfSpectrum || pass == DecomposePass::ExpandHalfSpectrum)
            return n % 2 ? 1 : inner;
        if (RealInput() || RealOutput())
            return 1;
        return pass == DecomposePass::MultiplySpectrum || factor == 2 ? inner : n;
    }
    bool operator==(const FftC2CDecompose& p) const
    {
        return pass == p.pass && n == p.n && factor == p.factor && inner == p.inner;
    }
    std::string ToString() const
    {
        return "C2C decomposition N=" + std::to_string(n) + " factor=" + std::to_string(factor) +
               " inner=" + std::to_string(inner) + " pass=" + std::to_string(static_cast<int>(pass));
    }
};

struct RealDecomposition {
    FftC2CDecompose prepare, finish;
};

inline RealDecomposition PlanRealDecomposition(int n, bool realInput)
{
    const int inner = n % 2 ? n : n / 2;
    return {{realInput ? DecomposePass::PackReal : DecomposePass::ExpandHalfSpectrum, n, 0, inner},
            {realInput ? DecomposePass::EmitHalfSpectrum : DecomposePass::UnpackReal, n, 0, inner}};
}

// smallestPrime is the first element of the ordered prime factorization of n.
inline FftC2CDecompose PlanC2CDecomposition(int n, int smallestPrime)
{
    if (n < 2 || n > INT32_MAX / 2 || smallestPrime < 2 || smallestPrime > n || n % smallestPrime != 0)
        return {};
    if (smallestPrime == n) {
        if (n > INT32_MAX / 4)
            return {};
        int length = 1;
        while (length < 2LL * n - 1)
            length *= 2;
        return {DecomposePass::PadChirp, n, 0, length};
    }
    int factor = smallestPrime;
    if ((n & (n - 1)) == 0) {
        // Double the binary factor while its new square still fits in n.
        while (factor <= (n / 4) / factor)
            factor *= 2;
    }
    return {DecomposePass::Transpose, n, factor, n / factor};
}
} // namespace AsdSip::OpParam
