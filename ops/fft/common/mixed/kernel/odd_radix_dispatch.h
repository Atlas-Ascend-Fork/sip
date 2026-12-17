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
#include "odd_symmetric.h"
#include "batched_vf.h"

namespace fft_mixed {
enum class OddStagePath { VecTile, WholeRow, SplitPrefix };

template <bool TwoFrequencies, int FixedRadix = 0, OddStagePath Path = OddStagePath::WholeRow>
__aicore__ inline void RunOddStageImpl(__ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* roots, int size, int rootN,
                                       int radix, int prev, int rows, int stride, bool complex)
{
    // Only the new single-row specializations skip identity outer twiddles at prev == 1.
    constexpr bool skipFirst = FixedRadix >= 29;
    // Cube batches rows only for prefixes shorter than eight points.
    constexpr int batchedRadix = FixedRadix >= 29 && Path == OddStagePath::WholeRow ? 0 : FixedRadix;
    if (complex && rows == 1)
        asc_vf_call<OddSymmetricStage<TwoFrequencies, true, skipFirst, FixedRadix>>(dim3(256), a, b, roots, size, rootN,
                                                                                    radix, prev);
    else
        asc_vf_call<BatchedOddStage<TwoFrequencies, true, false, batchedRadix>>(dim3(256), a, b, roots, size, rootN,
                                                                                radix, prev, rows, stride);
}

template <bool TwoFrequencies>
__aicore__ inline void RunMidPrimeC2R(__ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* roots, int size, int rootN,
                                      int radix, int prev, int rows, int stride)
{
    if (prev != 1)
        RunOddStageImpl<TwoFrequencies>(a, b, roots, size, rootN, radix, prev, rows, stride, true);
    else if (rows == 1)
        asc_vf_call<OddSymmetricStage<TwoFrequencies, true, true, 0, true>>(dim3(256), a, b, roots, size, rootN, radix,
                                                                            prev);
    else
        asc_vf_call<BatchedOddStage<TwoFrequencies, true, true, 0, true>>(dim3(256), a, b, roots, size, rootN, radix,
                                                                          prev, rows, stride);
}

template <bool TwoFrequencies, OddStagePath Path>
__aicore__ inline void RunOddStage(__ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* roots, int size, int rootN,
                                   int radix, int prev, int rows, int stride, bool complex)
{
    if (complex) {
        switch (radix) {
            case 11:
                RunOddStageImpl<TwoFrequencies, 11>(a, b, roots, size, rootN, radix, prev, rows, stride, true);
                return;
            case 13:
                RunOddStageImpl<TwoFrequencies, 13>(a, b, roots, size, rootN, radix, prev, rows, stride, true);
                return;
            case 17:
                RunOddStageImpl<TwoFrequencies, 17>(a, b, roots, size, rootN, radix, prev, rows, stride, true);
                return;
            case 19:
                RunOddStageImpl<TwoFrequencies, 19>(a, b, roots, size, rootN, radix, prev, rows, stride, true);
                return;
            case 23:
                RunOddStageImpl<TwoFrequencies, 23>(a, b, roots, size, rootN, radix, prev, rows, stride, true);
                return;
            default:
                break;
        }
        // Split prefixes have little work per core. Keep their original compact dispatch.
        if constexpr (Path != OddStagePath::SplitPrefix) {
            switch (radix) {
                case 29:
                    RunOddStageImpl<TwoFrequencies, 29, Path>(a, b, roots, size, rootN, radix, prev, rows, stride,
                                                              true);
                    return;
                case 31:
                    RunOddStageImpl<TwoFrequencies, 31, Path>(a, b, roots, size, rootN, radix, prev, rows, stride,
                                                              true);
                    return;
                case 37:
                    RunOddStageImpl<TwoFrequencies, 37, Path>(a, b, roots, size, rootN, radix, prev, rows, stride,
                                                              true);
                    return;
                case 41:
                    RunOddStageImpl<TwoFrequencies, 41, Path>(a, b, roots, size, rootN, radix, prev, rows, stride,
                                                              true);
                    return;
                case 43:
                    RunOddStageImpl<TwoFrequencies, 43, Path>(a, b, roots, size, rootN, radix, prev, rows, stride,
                                                              true);
                    return;
                case 47:
                    RunOddStageImpl<TwoFrequencies, 47, Path>(a, b, roots, size, rootN, radix, prev, rows, stride,
                                                              true);
                    return;
                default:
                    break;
            }
        }
    }
    // Real transforms and unsupported/composite internal radices retain the generic formula.
    RunOddStageImpl<TwoFrequencies>(a, b, roots, size, rootN, radix, prev, rows, stride, complex);
}
} // namespace fft_mixed
