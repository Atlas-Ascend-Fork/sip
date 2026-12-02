/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASDSIP_FFT_API_H
#define ASDSIP_FFT_API_H

#include "utils/aspb_status.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aclTensor aclTensor;

namespace AsdSip {
typedef void* asdFftHandle;

enum asdFftStatus { SUCCESS = 0, FAILED = 1 };

enum asdFftType {
    ASCEND_FFT_C2C = 0x10,
    ASCEND_FFT_C2R = 0x11,
    ASCEND_FFT_R2C = 0x12,
    ASCEND_STFT_C2C = 0x20,
    ASCEND_STFT_C2R = 0x21,
    ASCEND_STFT_R2C = 0x22,
    ASCEND_FFT_C2C_SEP = 0x30
};

enum asdFftDirection {
    ASCEND_FFT_FORWARD = 0x10,
    ASCEND_FFT_INVERSE = 0x11,
};

enum asdFft1dDimType {
    ASCEND_FFT_HORIZONTAL = 0x10,
    ASCEND_FFT_VERTICAL = 0x11,
};

// Writes a newly created opaque handle to handle. This allocates its basic data
// structures but does not initialize the FFT plan.
AsdSip::AspbStatus asdFftCreate(asdFftHandle& handle);

// Binds a stream to handle.
AsdSip::AspbStatus asdFftSetStream(asdFftHandle handle, void* stream);

// Initializes handle with 1D setting.
// Any given handle can only be initialized once.
AsdSip::AspbStatus asdFftMakePlan1D(asdFftHandle handle, int64_t fftSize, asdFftType fftType, asdFftDirection direction,
                                    int64_t batchSize,
                                    asdFft1dDimType dimType = asdFft1dDimType::ASCEND_FFT_HORIZONTAL);

AspbStatus asdFftIstftMakePlan(asdFftHandle handle, const aclTensor* input, const int64_t nFft,
                               const int64_t hopLengthOpt, const int64_t winLengthOpt, const bool center = true,
                               const bool normalized = false, const bool onesidedOpt = false, int64_t lengthOpt = 0,
                               const bool returnComplex = true);

// Executes a c2c fft transform.
// FFT execution consumes tensor base storage addresses and does not interpret arbitrary view strides;
// input/output tensors must use the contiguous row-major ND layout described by the plan.
AsdSip::AspbStatus asdFftExecC2C(asdFftHandle handle, const aclTensor* input, const aclTensor* output);

// Executes a c2c fft transform with real part and imag part separated.
AsdSip::AspbStatus asdFftExecC2CSeparated(asdFftHandle handle, const aclTensor* inputReal, const aclTensor* inputImag,
                                          const aclTensor* outputReal, const aclTensor* outputImag);

// Executes a c2r fft transform.
AsdSip::AspbStatus asdFftExecC2R(asdFftHandle handle, const aclTensor* input, const aclTensor* output);

// Executes a r2c fft transform.
AsdSip::AspbStatus asdFftExecR2C(asdFftHandle handle, const aclTensor* input, const aclTensor* output);

AspbStatus asdFftExecIstft(asdFftHandle handle, const aclTensor* input, const aclTensor* windowOpt,
                           const aclTensor* output);

// Destroy a handle, free all spaces allocated for it.
AsdSip::AspbStatus asdFftDestroy(asdFftHandle handle);

AsdSip::AspbStatus asdFftMakePlan2D(asdFftHandle handle, int64_t fftSizeX, int64_t fftSizeY, asdFftType fftType,
                                    asdFftDirection direction, int32_t batchSize);

AspbStatus asdFftMakePlan3D(asdFftHandle handle, int64_t fftSizeX, int64_t fftSizeY, int64_t fftSizeZ,
                            asdFftType fftType, asdFftDirection direction, int32_t batchSize);

AsdSip::AspbStatus asdFftGetWorkspaceSize(asdFftHandle handle, size_t& workspaceSize);

AsdSip::AspbStatus asdFftSetWorkspace(asdFftHandle handle, void* workspace);

AsdSip::AspbStatus asdFftSynchronize(asdFftHandle handle);

AsdSip::AspbStatus asdFftGetType(asdFftHandle handle, asdFftType& fftType);

// Shifts the zero-frequency component of batched complex slices to the center of each slice
// Input/output tensors are consumed as linear storage; arbitrary aclTensor view strides are not interpreted.
// (aligned with the reference CUDA fftShiftBatch2DKernel):
//   output[s][(r + (row + 1) / 2) % row][(c + (col + 1) / 2) % col] = input[s][r][c]
// input holds `batch` slices of `row` x `col` complex64 elements, slice s starting at element
// offset `s * dist`; output is a contiguous `batch` x `row` x `col` complex64 tensor.
// A non-positive `dist` means the input slices are contiguous (dist = row * col).
// NOTE: the current version supports 2D slices (row x col) only; support for other
// dimensions will be added in a later release.
AsdSip::AspbStatus asdFftShift(int64_t row, int64_t col, int64_t batch, int64_t dist, const aclTensor* input,
                               aclTensor* output, void* stream, void* workspace = nullptr);

// Inverse of asdFftShift, shifts the zero-frequency component back to the corner of
// Input/output tensors are consumed as linear storage; arbitrary aclTensor view strides are not interpreted.
// each batched complex slice (aligned with the reference CUDA ifftShiftScaleBatch2DKernel):
//   output[s][(r + row / 2) % row][(c + col / 2) % col] = scale * input[s][r][c]
// For even dimensions the permutations of asdFftShift / asdIfftShift coincide; for odd
// dimensions the shifts differ by one (floor instead of ceil).
// `scale` is an element-wise output multiplier (float32 arithmetic in the kernel) so that
// the inverse FFT normalization 1 / (row * col) can be folded into the shift pass;
// scale == 1 keeps the values bit-exact unchanged (pure permutation).
// input holds `batch` slices of `row` x `col` complex64 elements, slice s starting at
// element offset `s * dist`; output is a contiguous `batch` x `row` x `col` complex64 tensor.
// A non-positive `dist` means the input slices are contiguous (dist = row * col).
// NOTE: the current version supports 2D slices (row x col) only; support for other
// dimensions will be added in a later release.
AsdSip::AspbStatus asdIfftShift(int64_t row, int64_t col, int64_t batch, int64_t dist, double scale,
                                const aclTensor* input, aclTensor* output, void* stream, void* workspace = nullptr);
} // namespace AsdSip

#ifdef __cplusplus
}
#endif

#endif
