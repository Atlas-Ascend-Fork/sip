# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/fftoperation)

add_library(fft_core STATIC
    fft_core_common_func.cpp
    fft_core_common_func_utils.cpp
    fft_core_mix_base.cpp

    dft_core.cpp
    dft_core_sep.cpp

    fft_core_b.cpp
    fft_core_b_sep.cpp
    fft_core_n.cpp
    fft_core_stride.cpp

    fft_core_mix.cpp

    dft_c2r_core.cpp
    fft_c2r_core.cpp
    fft_c2r_arch35.cpp

    dft_r2c_core.cpp
    fft_r2c_core.cpp
    fft_r2c_arch35.cpp
    fft_c2c_arch35.cpp
    fft_c2c_regbase.cpp
    fft_c2c_large.cpp
    fft_real_regbase.cpp
    fft_real_stockham.cpp
    fft_mixed_common.cpp
    fft_c2c_decompose.cpp
    fft_c2c2d_arch35.cpp

    fft_core_any.cpp

    dd_core.cpp

    ddd_core_sep.cpp

    select_core.cpp

    fft_core_istft_any.cpp
)

target_include_directories(fft_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(fft_core PRIVATE ${PROJECT_SOURCE_DIR}/ops/fft/c2c/fft_regbase/fft_regbase/large)

target_link_libraries(fft_core PUBLIC fft_utils)
target_link_libraries(fft_core PUBLIC fft_operation)

target_include_directories(fft_core PRIVATE ${PROJECT_SOURCE_DIR}/ops/fft/real/fft_regbase/include)

target_include_directories(fft_core PRIVATE ${PROJECT_SOURCE_DIR}/ops/fft/c2c/fft_regbase/fft_regbase/optimized)

# Each Cube width needs its own device image so its static UB allocation fits.
if(TARGET ascendc_cpp_fft_cube_tail_ascend950)
    find_program(C2C_BISHENG bisheng HINTS "$ENV{ASCEND_HOME_PATH}/compiler/ccec_compiler/bin")
    if(NOT C2C_BISHENG)
        message(FATAL_ERROR "The Ascend950 split FFT kernels require the CANN bisheng compiler")
    endif()
    set(c2c_kernel_dir "${PROJECT_SOURCE_DIR}/ops/fft/common/mixed/kernel")
    set(c2c_include_dir "${PROJECT_SOURCE_DIR}/ops/include")
    file(GLOB c2c_headers CONFIGURE_DEPENDS "${c2c_kernel_dir}/*.h" "${c2c_include_dir}/params/fft_*.h")
    function(add_fft_split_kernels kind source)
        foreach(variant IN LISTS ARGN)
            set(obj "${CMAKE_CURRENT_BINARY_DIR}/fft_${kind}_split_${variant}.o")
            add_custom_command(OUTPUT "${obj}"
                COMMAND "${C2C_BISHENG}" -x asc --npu-arch=dav-3510 -std=c++17 -O2 -fPIC
                        -DSPLIT_KIND=${variant} "-I${c2c_include_dir}" "-I${c2c_kernel_dir}"
                        -c "${c2c_kernel_dir}/${source}" -o "${obj}"
                DEPENDS "${c2c_kernel_dir}/${source}" ${c2c_headers}
                VERBATIM)
            set_source_files_properties("${obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
            target_sources(fft_core PRIVATE "${obj}")
        endforeach()
    endfunction()
    add_fft_split_kernels(c2c row_split.asc 0 16 32 48 64)
    # C2R variants 0, 1 and 2 build the dispatcher, output and prefix respectively.
    add_fft_split_kernels(c2r c2r_split.asc 0 1 2 16 32 48 64)
    # R2C: 0 builds the prefix and output. The hundreds digit selects J/8
    # for each tail width, or 4 for J8 with half-spectrum writeback.
    add_fft_split_kernels(r2c r2c_split.asc 0 116 132 148 164 232 248 264 332 348 432 448 464)
    set(dynamic_prefix_obj "${CMAKE_CURRENT_BINARY_DIR}/fft_c2c_dynamic_prefix.o")
    add_custom_command(OUTPUT "${dynamic_prefix_obj}"
        COMMAND "${C2C_BISHENG}" -x asc --npu-arch=dav-3510 -std=c++17 -O2 -fPIC
                "-I${c2c_include_dir}" "-I${c2c_kernel_dir}"
                -c "${c2c_kernel_dir}/row_split_dynamic.asc" -o "${dynamic_prefix_obj}"
        DEPENDS "${c2c_kernel_dir}/row_split_dynamic.asc" ${c2c_headers}
        VERBATIM)
    set_source_files_properties("${dynamic_prefix_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
    target_sources(fft_core PRIVATE "${dynamic_prefix_obj}")
    foreach(width 16 32 48 64)
        set(obj "${CMAKE_CURRENT_BINARY_DIR}/fft_c2c_dynamic_tail_${width}.o")
        add_custom_command(OUTPUT "${obj}"
            COMMAND "${C2C_BISHENG}" -x asc --npu-arch=dav-3510 -std=c++17 -O2 -fPIC
                    -DTAIL_WIDTH=${width} "-I${c2c_include_dir}" "-I${c2c_kernel_dir}"
                    -c "${c2c_kernel_dir}/tail_dynamic.asc" -o "${obj}"
            DEPENDS "${c2c_kernel_dir}/tail_dynamic.asc" ${c2c_headers}
            VERBATIM)
        set_source_files_properties("${obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
        target_sources(fft_core PRIVATE "${obj}")
    endforeach()
    # Bisheng 9.2 fails to lower the fused vector loops. Use the existing
    # contiguous 1D passes and transposes on older toolchains.
    get_property(fft_cann_version GLOBAL PROPERTY SIP_CANN_VERSION)
    if(fft_cann_version VERSION_GREATER_EQUAL "9.3.0")
        set(stripes_obj "${CMAKE_CURRENT_BINARY_DIR}/fft2d_stripes.o")
        add_custom_command(OUTPUT "${stripes_obj}"
            COMMAND "${C2C_BISHENG}" -x asc --npu-arch=dav-3510 -std=c++17 -O2 -fPIC
                    "-I${c2c_include_dir}" "-I${c2c_kernel_dir}"
                    -c "${c2c_kernel_dir}/fft2d_stripes.asc" -o "${stripes_obj}"
            DEPENDS "${c2c_kernel_dir}/fft2d_stripes.asc" ${c2c_headers}
            VERBATIM)
        set_source_files_properties("${stripes_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
        target_sources(fft_core PRIVATE "${stripes_obj}")
        target_compile_definitions(fft_core INTERFACE ASDSIP_FFT2D_STRIPES)

        set(chirp_obj "${CMAKE_CURRENT_BINARY_DIR}/fft2d_chirp.o")
        set(chirp_reg "${PROJECT_SOURCE_DIR}/ops/fft/real/fft_regbase/fft_regbase/kernel/arch35/vendor")
        set(chirp_plan "${PROJECT_SOURCE_DIR}/ops/fft/c2c/fft_regbase/fft_regbase/large")
        set(chirp_src "${PROJECT_SOURCE_DIR}/ops/fft/c2c/decompose/kernel")
        add_custom_command(OUTPUT "${chirp_obj}"
            COMMAND "${C2C_BISHENG}" -x asc --npu-arch=dav-3510 -std=c++17 -O2 -fPIC
                    "-I${chirp_reg}" "-I${chirp_plan}" "-I${chirp_src}"
                    -c "${c2c_kernel_dir}/fft2d_chirp.asc" -o "${chirp_obj}"
            DEPENDS "${c2c_kernel_dir}/fft2d_chirp.asc" "${chirp_src}/chirp_boundary.h"
                    "${chirp_reg}/regbase_small_impl.h" "${chirp_reg}/regbase_small.h"
                    "${chirp_reg}/regbase_contiguous_impl.h" "${chirp_plan}/fft_c2c_plan.h"
            VERBATIM)
        set_source_files_properties("${chirp_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
        target_sources(fft_core PRIVATE "${chirp_obj}")
        target_compile_definitions(fft_core PRIVATE ASDSIP_FFT2D_CHIRP)
    endif()
    target_compile_definitions(fft_core PRIVATE ASDSIP_C2C_ROW_SPLIT)
    # Bisheng-generated host launchers call the Ascend C profiling runtime.
    target_link_libraries(fft_core PUBLIC ascendc_runtime runtime profapi ascendcl)
endif()
