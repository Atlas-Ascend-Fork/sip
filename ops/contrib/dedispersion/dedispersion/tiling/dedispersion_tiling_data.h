/**
 * Copyright (c) 2026 zjianting1 All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASDOPS_DEDISPERSION_TILING_DATA
#define ASDOPS_DEDISPERSION_TILING_DATA

#include <cstdint>

namespace AsdSip {
/**
 * 去色散 tiling 数据(kernel 侧按 4 字节偏移逐字段读取, 字段顺序不可随意调整)
 *
 * 切分方式: 输出按 (DM 组 × 时间片) 二维切开
 *   DM 组:  nDm 按 nDmPerBlk 分组, 共 nDmTiles 组
 *   时间片: nT 按 nTile 切片, 共 nTTiles 片
 *   tile 总数 = nDmTiles * nTTiles, 由 blockDim 个核 grid-stride 消费
 */
struct DedispersionTilingData {
    uint32_t nF{0};           // 频率通道数
    uint32_t nT{0};           // 时间采样数
    uint32_t nDm{0};          // 色散量个数
    uint32_t coreNum{0};      // 实际启用的 block 数 (= min(tile 总数, 向量核数))
    uint32_t nTile{0};        // 单个时间片长度(8 元素对齐)
    uint32_t nTTiles{0};      // 时间片个数
    uint32_t nDmPerBlk{0};    // 每个 DM 组包含的色散量个数
    uint32_t nDmTiles{0};     // DM 组个数
    float timeReso{1.0f};     // ms / 采样
    float downTimeRate{1.0f}; // 时间降采样倍数
};
} // namespace AsdSip
#endif // ASDOPS_DEDISPERSION_TILING_DATA
