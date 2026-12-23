# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

include_directories(
    $ENV{CODE_ROOT}/3rdparty/mki/include/mki/utils/platform
    $ENV{CODE_ROOT}/core/include
    $ENV{CODE_ROOT}/core/utils/include
    ${PROJECT_SOURCE_DIR}/ops
)
if(NOT TARGET asdsip_test_util)
    add_subdirectory($ENV{CODE_ROOT}/tests/ut/framework ${CMAKE_CURRENT_BINARY_DIR}/framework)
endif()
if(NOT TARGET gtest)
    add_subdirectory($ENV{CODE_ROOT}/3rdparty/googletest-1.14.0 ${CMAKE_CURRENT_BINARY_DIR}/googletest EXCLUDE_FROM_ALL)
endif()

set(SIP_UNITTEST_DIR $ENV{CODE_ROOT}/tests/ut/unittest)
# UT and smoke share one full project build, but use independent executables so ST XML
# contains only selected precision tests. Existing UT objects remain registered below.
set(SIP_PRECISION_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/test_blas_st.cpp
    ${CMAKE_CURRENT_LIST_DIR}/test_cmatinv_st.cpp
    ${CMAKE_CURRENT_LIST_DIR}/test_half_blas_st.cpp
    ${CMAKE_CURRENT_LIST_DIR}/test_layout_st.cpp
    ${CMAKE_CURRENT_LIST_DIR}/test_signal_st.cpp
    ${CMAKE_CURRENT_LIST_DIR}/test_sweep_st.cpp
    ${CMAKE_CURRENT_LIST_DIR}/test_matrix_sweep_st.cpp
    ${CMAKE_CURRENT_LIST_DIR}/test_base_sweep_st.cpp
    ${CMAKE_CURRENT_LIST_DIR}/test_fft_domain_sweep_st.cpp
)
set(SIP_ST_MAIN_SOURCES ${SIP_UNITTEST_DIR}/custom_main.cpp ${SIP_UNITTEST_DIR}/test_common.cpp)
set(SIP_ST_EXISTING_SOURCES
    ${SIP_UNITTEST_DIR}/base/asd_mul/test_asd_mul.cpp
    ${SIP_UNITTEST_DIR}/base/conj/test_conj.cpp
    ${SIP_UNITTEST_DIR}/base/kaiser_window/test_kaiser_window.cpp
    ${SIP_UNITTEST_DIR}/base/solve/test_solve.cpp
    ${SIP_UNITTEST_DIR}/blas/ccopy/test_ccopy.cpp
    ${SIP_UNITTEST_DIR}/blas/cdotc/test_cdotc.cpp
    ${SIP_UNITTEST_DIR}/blas/cdotu/test_cdotu.cpp
    ${SIP_UNITTEST_DIR}/blas/cgemv/test_cgemv_trans.cpp
    ${SIP_UNITTEST_DIR}/blas/cgemv_batched/test_cgemv_batched.cpp
    ${SIP_UNITTEST_DIR}/blas/cscal/test_cscal_tail.cpp
    ${SIP_UNITTEST_DIR}/blas/interpolation/test_interpolation.cpp
    ${SIP_UNITTEST_DIR}/blas/negativedim/test_blas_iamax_stride.cpp
    ${SIP_UNITTEST_DIR}/blas/scnrm2/test_scnrm2.cpp
    ${SIP_UNITTEST_DIR}/blas/scopy/test_scopy.cpp
    ${SIP_UNITTEST_DIR}/blas/sdot/test_sdot.cpp
    ${SIP_UNITTEST_DIR}/blas/smatinv_batched/test_smatinv_batched.cpp
    ${SIP_UNITTEST_DIR}/blas/snrm2/test_snrm2.cpp
    ${SIP_UNITTEST_DIR}/blas/ssyr/test_ssyr.cpp
    ${SIP_UNITTEST_DIR}/blas/ssyr2/test_ssyr2.cpp
    ${SIP_UNITTEST_DIR}/blas/strmm/test_strmm.cpp
    ${SIP_UNITTEST_DIR}/fft/1d/c2c/test_c2c_twiddle_tables.cpp
    ${SIP_UNITTEST_DIR}/fft/1d/c2c/test_fft_c2c_1d.cpp
    ${SIP_UNITTEST_DIR}/fft/1d/c2r/test_fft_c2r_1d.cpp
    ${SIP_UNITTEST_DIR}/fft/1d/r2c/test_fft_r2c_1d.cpp
    ${SIP_UNITTEST_DIR}/fft/2d/c2c/fft_coeffs.cpp
    ${SIP_UNITTEST_DIR}/fft/2d/c2c/test_fft_c2c_2d.cpp
    ${SIP_UNITTEST_DIR}/fft/3d/c2c/test_fft_c2c_3d.cpp
    ${SIP_UNITTEST_DIR}/fft/istft/test_fft_istft.cpp
)

add_library(sip_precision_sources OBJECT ${SIP_PRECISION_SOURCES})
target_include_directories(sip_precision_sources PRIVATE
    $ENV{CODE_ROOT}
    ${SIP_UNITTEST_DIR}
    $ENV{CODE_ROOT}/tests/ut/framework
    $ENV{CODE_ROOT}/3rdparty/googletest-1.14.0/googletest/include
    $ENV{CODE_ROOT}/core/blas/blasplan/include
    $ENV{CODE_ROOT}/core/include
    $ENV{CODE_ROOT}/core/utils/include
    $ENV{CODE_ROOT}/ops/include
    $ENV{ASCEND_HOME_PATH}/include
    $ENV{ASCEND_HOME_PATH}/include/aclnn
)
target_link_libraries(sip_precision_sources PRIVATE asdsip_test_util gtest)
target_compile_options(sip_precision_sources PRIVATE -Wno-sign-compare -Wno-narrowing)

if("$ENV{TEST_TYPE}" STREQUAL "UT" OR "$ENV{TEST_TYPE}" STREQUAL "ST")
    add_executable(ops_st_test
        ${SIP_ST_MAIN_SOURCES}
        ${SIP_ST_EXISTING_SOURCES}
        $<TARGET_OBJECTS:sip_precision_sources>
    )
    target_include_directories(ops_st_test PRIVATE
        $ENV{CODE_ROOT}
        ${SIP_UNITTEST_DIR}
        $ENV{CODE_ROOT}/tests/ut/framework
        $ENV{CODE_ROOT}/3rdparty/googletest-1.14.0/googletest/include
        $ENV{CODE_ROOT}/core/blas/blasplan/include
        $ENV{CODE_ROOT}/core/include
        $ENV{CODE_ROOT}/core/utils/include
        $ENV{CODE_ROOT}/ops/include
        $ENV{ASCEND_HOME_PATH}/include
        $ENV{ASCEND_HOME_PATH}/include/aclnn
    )
    target_compile_options(ops_st_test PRIVATE -Wno-sign-compare -Wno-narrowing)
    target_link_directories(ops_st_test PRIVATE $ENV{CODE_ROOT}/3rdparty/googletest/lib)
    target_link_libraries(ops_st_test PRIVATE asdsip_test_util asdsip_host gtest
        $ENV{ASCEND_HOME_PATH}/lib64/libascendcl.so
        $ENV{ASCEND_HOME_PATH}/lib64/libnnopbase.so
        $ENV{ASCEND_HOME_PATH}/lib64/libopapi.so
        $ENV{ASCEND_HOME_PATH}/lib64/libunified_dlog.so
    )
    install(TARGETS ops_st_test DESTINATION bin)
endif()
