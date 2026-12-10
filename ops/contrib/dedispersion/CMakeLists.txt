# ----------------------------------------------------------------------------
# Copyright (c) 2026 zjianting1 All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(dedispersion_src
    ${CMAKE_CURRENT_LIST_DIR}/dedispersion_operation.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dedispersion_kernel.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dedispersion/tiling/dedispersion_tiling.cpp
)

add_operation(DedispersionOperation "${dedispersion_src}")

# 纯向量 kernel: 通道 vector, 目标 soc ascend910b, 入口类 DedispersionKernel
add_kernel(dedispersion ascend910b vector
    dedispersion/op_kernel/dedispersion.cpp
    DedispersionKernel)
