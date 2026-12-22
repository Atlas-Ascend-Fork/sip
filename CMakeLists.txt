# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# add_link_options（host_config.cmake 与下方链接选项）为 CMake 3.13 引入命令，
# 最低版本声明须与实际命令依赖一致（issue #376）；README 依赖清单已要求 cmake >= 3.16.0
cmake_minimum_required(VERSION 3.13)
project("asdsipboost")

option(USE_CXX11_ABI "USE_CXX11_ABI" OFF)
option(USE_MSDEBUG "USE_MSDEBUG" OFF)
option(USE_MSSANITIZER "USE_MSSANITIZER" OFF)

if(NOT "$ENV{NEED_COMPILE_RT}" STREQUAL  "TRUE")
    add_compile_options(-Wfloat-equal -fno-common)
endif()

message(STATUS "USE_CXX11_ABI:${USE_CXX11_ABI}")
message(STATUS "USE_MSDEBUG:${USE_MSDEBUG}")
message(STATUS "USE_MSSANITIZER:${USE_MSSANITIZER}")

# compile flag
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${PROJECT_SOURCE_DIR}/output" CACHE PATH "..." FORCE)
endif()
message(STATUS "CMAKE_INSTALL_PREFIX:${CMAKE_INSTALL_PREFIX}")

set(NAMESPACE "AsdSip")
set(THIRD_PARTY_DIR "${CMAKE_CURRENT_LIST_DIR}/3rdparty")
set(MKI_PACKAGE_DIR "${THIRD_PARTY_DIR}/mki")
set(OP_LIST_YAML_DIR "${CMAKE_CURRENT_LIST_DIR}/configs")
set(MKI_SCRIPT_DIR "${MKI_PACKAGE_DIR}/scripts")

include(${PROJECT_SOURCE_DIR}/cmake/host_config.cmake)

# ops-fft 联合构建 (源码级联编译制品): 3rdparty/ops-fft/lib/<soc>/libcann_ops_fft.so
# 仅当 build.sh --use_ops_fft 且源码编译制品就绪时链接, 环境变量 OPS_FFT_PKG_VALID/OPS_FFT_SOC
# 由 build.sh 导出; 默认构建与直接 cmake 均不链接
if("$ENV{OPS_FFT_PKG_VALID}" STREQUAL "1")
    set(OPS_FFT_LIB ${THIRD_PARTY_DIR}/ops-fft/lib/$ENV{OPS_FFT_SOC}/libcann_ops_fft.so)
    if(EXISTS ${OPS_FFT_LIB})
        add_library(ops_fft SHARED IMPORTED GLOBAL)
        set_target_properties(ops_fft PROPERTIES IMPORTED_LOCATION ${OPS_FFT_LIB})
        message(STATUS "ops-fft package (source build): ${OPS_FFT_LIB}")
    else()
        message(WARNING "ops-fft package not found (${OPS_FFT_LIB}), ops-fft backend unavailable")
    endif()
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pipe -fstack-protector-all")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-copy")
message(STATUS "CMAKE_CXX_FLAGS:${CMAKE_CXX_FLAGS}")

if("$ENV{TEST_TYPE}" STREQUAL "UT" OR "$ENV{TEST_TYPE}" STREQUAL "ST")
    add_definitions(-DUNITTEST)
endif()

ADD_LINK_OPTIONS(-s)
# 优化等级防护（issue #377）：目录级 -O2 位于命令行末尾会覆盖 CMAKE_CXX_FLAGS 中
# 先行追加的显式 -O（TEST_TYPE=FT 的 -O0、ENABLE_COVERAGE 的 -O3）。GCC 以最后一个
# -O 为准，故 FT/ENABLE_COVERAGE 配置下不再追加 -O2（-D_FORTIFY_SOURCE=2 在 -O0 下
# 为 no-op，一并豁免避免 gcc 告警）；UT/ST/普通构建维持 -O2 不变
if(NOT ("$ENV{TEST_TYPE}" STREQUAL "FT") AND NOT ENABLE_COVERAGE)
    add_compile_options(
        -D_FORTIFY_SOURCE=2 -O2
        )
endif()

include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/core/utils/include
    $ENV{ASCEND_HOME_PATH}/include
    $ENV{ASCEND_HOME_PATH}/include/aclnn
)

link_directories(
    $ENV{ASCEND_HOME_PATH}/lib64
)


if("$ENV{NEED_COMPILE_RT}" STREQUAL "TRUE")
    if("$ENV{TEST_TYPE}" STREQUAL "UT")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprofile-arcs -ftest-coverage -Wno-error")
        set(CMAKE_CXX_OUTPUT_EXTENSION_REPLACE 1)
    elseif("$ENV{TEST_TYPE}" STREQUAL "FT")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprofile-arcs -ftest-coverage -O0 -fsanitize-coverage=trace-pc -Wno-error")
        set(CMAKE_CXX_OUTPUT_EXTENSION_REPLACE 1)
        if("$ENV{USE_ASAN}" STREQUAL "ON")
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fsanitize=undefined -fPIC")
        endif()
    elseif("$ENV{TEST_TYPE}" STREQUAL "ST")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprofile-arcs -ftest-coverage -Wno-error")
        set(CMAKE_CXX_OUTPUT_EXTENSION_REPLACE 1)
    endif()
# else()
#     add_subdirectory(example)
endif()

add_subdirectory(imported_libs)
add_subdirectory(ops)
add_subdirectory(core)

# Tests link the libraries produced by this build. Define those targets first so
# CMake emits target paths and build dependencies instead of unresolved -l flags.
if("$ENV{NEED_COMPILE_RT}" STREQUAL "TRUE")
    add_subdirectory(tests)
endif()

install(FILES ${MKI_PACKAGE_DIR}/lib/libmki_static.a DESTINATION lib)
install(FILES ${MKI_PACKAGE_DIR}/lib/libmki.so DESTINATION lib)
