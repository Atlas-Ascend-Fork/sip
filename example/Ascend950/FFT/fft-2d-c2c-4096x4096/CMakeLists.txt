# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Standalone single-operator CMake project.  The operator is a fused 2D C2C FFT
# over [4096, 4096] complex64 (both axes).  One __mix__(1,2) kernel performs four
# stages: row FFT (ex99 engine) -> transpose -> row FFT -> transpose, i.e.
#   fft2(X) = ( fft( (fft(X, axis=1)).T, axis=1 ) ).T
# AIC runs the row FFT GEMM (16x16x16), AIV runs deinterleave/twiddle/radix-2 and
# the 64x64 SIMT transpose stages.
#
# Build:  bash build.sh   (sources set_env.sh if ASCEND_HOME_PATH is unset)

cmake_minimum_required(VERSION 3.16)

set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "NPU architecture: dav-3510")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ASC REQUIRED)

project(fft_2d_c2c_4096x4096 LANGUAGES ASC CXX)

# Whole program (host entry + kernel) is compiled as ASC, the same convention
# used by the Catlass examples.  Host code and the __mix__ kernel share the
# fft_*.h headers.
set(FFT_SOURCES
    fft_c2c_2d.cpp
    fft_plan.cpp
    fft_tiling.cpp
    fft_kernel_fft.cpp
)

set_source_files_properties(${FFT_SOURCES} PROPERTIES LANGUAGE ASC)

add_executable(fft_2d_c2c_4096x4096 ${FFT_SOURCES})

set_target_properties(fft_2d_c2c_4096x4096 PROPERTIES LINKER_LANGUAGE ASC)

target_include_directories(fft_2d_c2c_4096x4096 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    $ENV{ASCEND_HOME_PATH}/include
    $ENV{ASCEND_HOME_PATH}/include/aclnn
)

target_compile_options(fft_2d_c2c_4096x4096 PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>
    $<$<COMPILE_LANGUAGE:ASC>:--cce-auto-sync=off>
    $<$<COMPILE_LANGUAGE:ASC>:-DENABLE_CV_COMM_VIA_SSBUF=true>
)

target_compile_definitions(fft_2d_c2c_4096x4096 PRIVATE
    CATLASS_ARCH=3510
    ENABLE_CV_COMM_VIA_SSBUF=true
)

link_directories(fft_2d_c2c_4096x4096 PRIVATE $ENV{ASCEND_HOME_PATH}/lib64)

target_link_libraries(fft_2d_c2c_4096x4096 PRIVATE
    ascendc_runtime runtime profapi mmpa ascend_dump c_sec error_manager ascendcl
    tiling_api nnopbase platform
    dl
    m
)

if(EXISTS $ENV{ASCEND_HOME_PATH}/lib64/libascendalog.so)
    target_link_libraries(fft_2d_c2c_4096x4096 PRIVATE ascendalog)
endif()
if(EXISTS $ENV{ASCEND_HOME_PATH}/lib64/libunified_dlog.so)
    target_link_libraries(fft_2d_c2c_4096x4096 PRIVATE unified_dlog)
endif()

# HAL 库路径按主机架构推导（对齐 fft-2d-r2c-4096x4096 写法与主 build.sh 的 ${HOSTTYPE}-linux 惯例），
# 避免 aarch64 环境链接到不存在的 x86_64-linux 路径
set(ASDSIP_HOST_ARCH "x86_64")
if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(ASDSIP_HOST_ARCH "aarch64")
endif()
# Search the active SDK on every configure, even after switching CANN versions.
set(ASDSIP_HAL_DEVLIB $ENV{ASCEND_HOME_PATH}/${ASDSIP_HOST_ARCH}-linux/devlib)
unset(ASDSIP_HAL_LIBRARY CACHE)
find_library(ASDSIP_HAL_LIBRARY NAMES libascend_hal.so
    PATHS ${ASDSIP_HAL_DEVLIB}/linux/${ASDSIP_HOST_ARCH} ${ASDSIP_HAL_DEVLIB}
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
if(NOT ASDSIP_HAL_LIBRARY)
    message(FATAL_ERROR
        "CANN HAL for ${ASDSIP_HOST_ARCH} was not found. Checked:\n"
        "  ${ASDSIP_HAL_DEVLIB}/linux/${ASDSIP_HOST_ARCH}/libascend_hal.so\n"
        "  ${ASDSIP_HAL_DEVLIB}/libascend_hal.so")
endif()
target_link_libraries(fft_2d_c2c_4096x4096 PRIVATE ${ASDSIP_HAL_LIBRARY})

# -----------------------------------------------------------------------------------------------------------
# fft_mmad reusable device-trio self-test (standalone; not yet wired into the FFT pipeline above).
# Reuses the same vendored include/ and build recipe as fft_2d_c2c_4096x4096.
# -----------------------------------------------------------------------------------------------------------
add_executable(fft_mmad_selftest fft_mmad_main.cpp)

set_source_files_properties(fft_mmad_main.cpp PROPERTIES LANGUAGE ASC)

set_target_properties(fft_mmad_selftest PROPERTIES LINKER_LANGUAGE ASC)

target_include_directories(fft_mmad_selftest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    $ENV{ASCEND_HOME_PATH}/include
    $ENV{ASCEND_HOME_PATH}/include/aclnn
)

target_compile_options(fft_mmad_selftest PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>
    $<$<COMPILE_LANGUAGE:ASC>:--cce-auto-sync=off>
    $<$<COMPILE_LANGUAGE:ASC>:-DENABLE_CV_COMM_VIA_SSBUF=true>
)

target_compile_definitions(fft_mmad_selftest PRIVATE
    CATLASS_ARCH=3510
    ENABLE_CV_COMM_VIA_SSBUF=true
)

target_link_libraries(fft_mmad_selftest PRIVATE
    ascendc_runtime runtime profapi mmpa ascend_dump c_sec error_manager ascendcl
    tiling_api nnopbase platform
    dl
    m
)

if(EXISTS $ENV{ASCEND_HOME_PATH}/lib64/libascendalog.so)
    target_link_libraries(fft_mmad_selftest PRIVATE ascendalog)
endif()
if(EXISTS $ENV{ASCEND_HOME_PATH}/lib64/libunified_dlog.so)
    target_link_libraries(fft_mmad_selftest PRIVATE unified_dlog)
endif()

target_link_libraries(fft_mmad_selftest PRIVATE ${ASDSIP_HAL_LIBRARY})
