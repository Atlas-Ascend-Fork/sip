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
    MergeSmall,
    PadChirp,
    MultiplySpectrum,
    ExtractChirp,
    PackReal,
    EmitHalfSpectrum,
    ExpandHalfSpectrum,
    UnpackReal,
    ExpandChirp,
    UnpackChirp,
    PackChirp,
    EmitChirp
};

// Complex passes operate on a contiguous group of rows. Coefficients are shared.
// Bluestein passes use inner as their power-of-two convolution length.
struct FftC2CDecompose {
    DecomposePass pass;
    int32_t n, factor, inner;
    int32_t rows = 1;

    bool RealInput() const { return pass == DecomposePass::PackReal || pass == DecomposePass::PackChirp; }
    bool RealOutput() const { return pass == DecomposePass::UnpackReal || pass == DecomposePass::UnpackChirp; }
    bool RealChirp() const
    {
        return pass == DecomposePass::PackChirp || pass == DecomposePass::EmitChirp ||
               pass == DecomposePass::ExpandChirp || pass == DecomposePass::UnpackChirp;
    }
    // In a fused boundary n is the public real length and inner is the convolution length.
    int ChirpLength() const { return RealChirp() && n % 2 == 0 ? n / 2 : n; }

    bool Valid() const
    {
        // Device indices address interleaved float pairs as 2*j and 2*j+1.
        if (n < 2 || inner < 2 || rows < 1 || int64_t(n) * rows > INT32_MAX / 2 ||
            int64_t(inner) * rows > INT32_MAX / 2)
            return false;
        switch (pass) {
            case DecomposePass::Transpose:
            case DecomposePass::TwiddleTranspose:
            case DecomposePass::MergeSmall:
                return factor >= 2 && int64_t(factor) * inner == n &&
                       (pass != DecomposePass::MergeSmall || factor <= 4);
            case DecomposePass::PadChirp:
            case DecomposePass::MultiplySpectrum:
            case DecomposePass::ExtractChirp:
                return factor == 0 && (inner & (inner - 1)) == 0 && inner >= 2LL * n - 1;
            case DecomposePass::PackChirp:
            case DecomposePass::EmitChirp:
            case DecomposePass::ExpandChirp:
            case DecomposePass::UnpackChirp:
                return factor == 0 && n <= (1 << 27) && inner <= (1 << 28) && (inner & (inner - 1)) == 0 &&
                       inner >= 2LL * ChirpLength() - 1;
            case DecomposePass::PackReal:
            case DecomposePass::EmitHalfSpectrum:
            case DecomposePass::ExpandHalfSpectrum:
            case DecomposePass::UnpackReal:
                return factor == 0 && n <= (1 << 27) && inner == (n % 2 ? n : n / 2);
        }
        return false;
    }
    // Bound the two complex64 staging arrays to 16 MiB combined, or one
    // complete row for a larger transform. Round up per group to balance tails.
    int GroupRows(int batch) const
    {
        constexpr int maxPoints = 1 << 20;
        const int points = factor ? n : inner;
        if (points <= 0 || batch <= 0)
            return 0;
        if (points >= maxPoints)
            return 1;
        const int groups = 1 + (batch - 1) / (maxPoints / points);
        return 1 + (batch - 1) / groups;
    }
    int InputLength() const
    {
        if (pass == DecomposePass::ExpandHalfSpectrum || pass == DecomposePass::ExpandChirp)
            return rows * (n / 2 + 1);
        if (pass == DecomposePass::EmitHalfSpectrum || pass == DecomposePass::EmitChirp || RealOutput())
            return rows * inner;
        return rows * (pass == DecomposePass::MultiplySpectrum || pass == DecomposePass::ExtractChirp ? inner : n);
    }
    int OutputLength() const
    {
        if (pass == DecomposePass::EmitHalfSpectrum || pass == DecomposePass::EmitChirp)
            return rows * (n / 2 + 1);
        if (RealInput() || pass == DecomposePass::ExpandHalfSpectrum || pass == DecomposePass::ExpandChirp)
            return rows * inner;
        return rows * (pass == DecomposePass::MultiplySpectrum || pass == DecomposePass::PadChirp ? inner : n);
    }
    int CoefficientLength() const
    {
        if (RealChirp())
            return n; // K chirp values plus K boundary roots for even lengths.
        if (pass == DecomposePass::EmitHalfSpectrum || pass == DecomposePass::ExpandHalfSpectrum)
            return n % 2 ? 1 : inner;
        if (RealInput() || RealOutput())
            return 1;
        return pass == DecomposePass::MultiplySpectrum || factor == 2 ? inner : n;
    }
    bool operator==(const FftC2CDecompose& p) const
    {
        return pass == p.pass && n == p.n && factor == p.factor && inner == p.inner && rows == p.rows;
    }
    std::string ToString() const
    {
        return "C2C decomposition N=" + std::to_string(n) + " factor=" + std::to_string(factor) +
               " inner=" + std::to_string(inner) + " rows=" + std::to_string(rows) +
               " pass=" + std::to_string(static_cast<int>(pass));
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
} // namespace AsdSip::OpParam
