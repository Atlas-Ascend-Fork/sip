# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
add_operation(FftC2CDecomposeOperation operation.cpp)
add_kernel(fft_c2c_decompose ascend950 vector kernel/decompose.asc FftC2CDecomposeKernel
    CACHE_POLICY compiler-default
    INCLUDE_DIRECTORIES ${PROJECT_SOURCE_DIR}/ops/include
    DEPENDS ${PROJECT_SOURCE_DIR}/ops/include/params/fft_c2c_decompose.h
            ${CMAKE_CURRENT_SOURCE_DIR}/kernel/chirp_boundary.h)
