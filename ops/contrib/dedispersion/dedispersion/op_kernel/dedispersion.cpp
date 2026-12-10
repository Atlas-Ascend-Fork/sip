/**
 * Copyright (c) 2026 zjianting1 All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../tiling/dedispersion_tiling_data.h"
#include "dedispersion.h"

using namespace AscendC;

// tiling 数据按 4 字节偏移逐字段读取, 与 DedispersionTilingData 的字段顺序严格一致。
// 只支持 ascend910b(220) 及以上: 该架构可以直接从 GM 读标量。
inline __aicore__ void InitTilingData(const __gm__ uint8_t* pTilingdata, AsdSip::DedispersionTilingData* t)
{
    t->nF = *(const __gm__ uint32_t*)(pTilingdata + 0);
    t->nT = *(const __gm__ uint32_t*)(pTilingdata + 4);
    t->nDm = *(const __gm__ uint32_t*)(pTilingdata + 8);
    t->coreNum = *(const __gm__ uint32_t*)(pTilingdata + 12);
    t->nTile = *(const __gm__ uint32_t*)(pTilingdata + 16);
    t->nTTiles = *(const __gm__ uint32_t*)(pTilingdata + 20);
    t->nDmPerBlk = *(const __gm__ uint32_t*)(pTilingdata + 24);
    t->nDmTiles = *(const __gm__ uint32_t*)(pTilingdata + 28);
    t->timeReso = *(const __gm__ float*)(pTilingdata + 32);
    t->downTimeRate = *(const __gm__ float*)(pTilingdata + 36);
}

// 入口: data/freq/dm -> out, workspace 不使用(输出按 tile 唯一归属, 无需归约)
extern "C" __global__ __aicore__ void dedispersion(GM_ADDR data, GM_ADDR freq, GM_ADDR dm, GM_ADDR out,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    AsdSip::DedispersionTilingData tilingData;
    InitTilingData(tiling, &tilingData);

    Dedisperse::Dedispersion op;
    op.Init(data, freq, dm, out, &tilingData);
    op.Process();
}
