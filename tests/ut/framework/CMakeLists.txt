# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# core/CMakeLists.txt 在 TEST_TYPE=ST 时不定义 asdsip（PR 832 前的既有约定，外部工程
# 以 add_subdirectory(core) 内嵌本仓时依赖该约定避免重复链接）。但 smoke 的 ST 构建
# 仍需要 asdsip_test_util 与 output/lib/libasdsip.so（example 链接），故 ST 构建时在
# 测试树内定义等价目标；UT/普通构建 core 已定义，直接复用。
if(NOT TARGET asdsip)
    add_library(asdsip SHARED $<TARGET_OBJECTS:utils> $<TARGET_OBJECTS:blas> $<TARGET_OBJECTS:fft> $<TARGET_OBJECTS:base> $<TARGET_OBJECTS:filter> $<TARGET_OBJECTS:interpolation> $<TARGET_OBJECTS:contrib>)
    target_link_libraries(asdsip PUBLIC utils base blas fft filter interpolation contrib asdsip_core)
    if(TARGET ops_fft)
        target_link_libraries(asdsip PRIVATE "-Wl,--no-as-needed,${OPS_FFT_LIB},--as-needed")
    endif()
    install(TARGETS asdsip DESTINATION lib)
endif()

file(GLOB_RECURSE TEST_UTIL_SOURCE_FILES "${CMAKE_CURRENT_LIST_DIR}/test_util/*.cpp")
add_library(asdsip_test_util ${TEST_UTIL_SOURCE_FILES})
target_include_directories(asdsip_test_util PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}
    $ENV{CODE_ROOT}/3rdparty/mki/include
    ${PROJECT_SOURCE_DIR}/ops/include
)
target_link_libraries(asdsip_test_util PUBLIC asdsip asdsip_core)
