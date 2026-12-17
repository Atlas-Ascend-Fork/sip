# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_operation(FftMixedCommonOperation operation.cpp)
add_kernel(fft_mixed_common ascend950 vector kernel/mixed.asc FftMixedCommonKernel
    CACHE_POLICY compiler-default
    INCLUDE_DIRECTORIES ${PROJECT_SOURCE_DIR}/ops/include
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/kernel/row_fft.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/c2r_vec.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/r2c_vec.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/batched_vf.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/tile_simd.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/odd_symmetric.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/odd_radix_dispatch.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/radix7_first.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/small_radix_flat.h
        ${PROJECT_SOURCE_DIR}/ops/include/params/fft_c2c_fused_schedule.h
        ${PROJECT_SOURCE_DIR}/ops/include/params/fft_mixed_common.h
        ${PROJECT_SOURCE_DIR}/ops/include/params/fft_c2c_row_layout.h)
add_kernel(fft_cube_tail ascend950 mix kernel/cube_tail.asc FftCubeTailKernel
    CACHE_POLICY compiler-default
    INCLUDE_DIRECTORIES ${PROJECT_SOURCE_DIR}/ops/include
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/kernel/cube_tail_tiles.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/c2r_cube.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/row_fft.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/c2r_vec.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/r2c_vec.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/batched_vf.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/tile_simd.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/odd_symmetric.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/odd_radix_dispatch.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/radix7_first.h
        ${CMAKE_CURRENT_LIST_DIR}/kernel/small_radix_flat.h
        ${PROJECT_SOURCE_DIR}/ops/include/params/fft_c2c_fused_schedule.h
        ${PROJECT_SOURCE_DIR}/ops/include/params/fft_mixed_common.h
        ${PROJECT_SOURCE_DIR}/ops/include/params/fft_c2c_row_layout.h)
