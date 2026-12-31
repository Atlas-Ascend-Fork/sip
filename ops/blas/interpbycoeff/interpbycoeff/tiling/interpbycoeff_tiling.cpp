/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <complex>

#include "mki/utils/platform/platform_info.h"
#include "utils/assert.h"
#include "log/log.h"
#include "tiling/tiling_api.h"
#include "interpbycoeff.h"
#include "interpbycoeff_tiling_data.h"
#include "interpbycoeff_tiling.h"

using namespace matmul_tiling;

namespace AsdSip {
using namespace Mki;

constexpr int32_t REPEAT_32 = 64;
constexpr int32_t REPEAT_64 = 32;
constexpr int32_t BASE_MATMUL_SIZE = 16;
constexpr int32_t L0_SIZE = 65536;
constexpr int32_t DEFAULT_CUBE_NUM = 20;

void LogTiling(InterpByCoeffTilingData tilingDataPtr)
{
    ASDSIP_LOG(INFO) << "  batch : " << tilingDataPtr.batch;
    ASDSIP_LOG(INFO) << "  rsNum : " << tilingDataPtr.rsNum;
    ASDSIP_LOG(INFO) << "  totalSubcarrier : " << tilingDataPtr.totalSubcarrier;
    ASDSIP_LOG(INFO) << "  interpLength : " << tilingDataPtr.interpLength;
    ASDSIP_LOG(INFO) << "  batchPerCore : " << tilingDataPtr.batchPerCore;
    ASDSIP_LOG(INFO) << "  tailBatch : " << tilingDataPtr.tailBatch;
    ASDSIP_LOG(INFO) << "  splitN : " << tilingDataPtr.splitN;
    ASDSIP_LOG(INFO) << "  splitLength : " << tilingDataPtr.splitLength;
    ASDSIP_LOG(INFO) << "  blocksPerBatch : " << tilingDataPtr.blocksPerBatch;
    ASDSIP_LOG(INFO) << "  blockLength : " << tilingDataPtr.blockLength;
    ASDSIP_LOG(INFO) << "  usedCubeCoreNum : " << tilingDataPtr.usedCubeCoreNum;
    ASDSIP_LOG(INFO) << "  workspaceSize : " << tilingDataPtr.workspaceSize;
    ASDSIP_LOG(INFO) << "  dataType : " << tilingDataPtr.dataType;
}

bool InterpByCoeffTCubeTiling(uint8_t* tilingData, int32_t tilingKey)
{
    matmul_tiling::MatmulApiTiling tilingApi;
    optiling::TCubeTiling tCubeTiling;

    InterpByCoeffTilingData* tilingDataPtr = reinterpret_cast<AsdSip::InterpByCoeffTilingData*>(tilingData);
    int32_t matSizeM = tilingDataPtr->interpLength;
    // 先扩位再乘（issue #859，对齐 !767 姊妹算子扩位口径）：totalSubcarrier 经入口上界守卫约束在
    // INT32_MAX/2 内，此处 64 位中间值收窄回 int32 不会回绕
    int32_t matSizeN = static_cast<int32_t>(static_cast<int64_t>(tilingDataPtr->totalSubcarrier) * 2);
    int32_t matSizeK = tilingDataPtr->rsNum * 2;

    if (tilingKey == 1) {
        tilingApi.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        tilingApi.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        tilingApi.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        tilingApi.SetBiasType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    } else {
        tilingApi.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
        tilingApi.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
        tilingApi.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
        tilingApi.SetBiasType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
    }
    tilingApi.SetShape(matSizeM, matSizeN, matSizeK);
    tilingApi.SetOrgShape(matSizeM, matSizeN, matSizeK);
    tilingApi.SetBufferSpace(-1, -1, -1);
    tilingApi.SetBias(false);

    int ret = tilingApi.GetTiling(tCubeTiling);
    if (ret == -1) {
        ASDSIP_LOG(ERROR) << "gen tiling failed";
        return false;
    }
    uint32_t tilingSize = tCubeTiling.GetDataSize();
    tCubeTiling.SaveToBuffer(tilingData + sizeof(InterpByCoeffTilingData), tilingSize);
    return true;
}

namespace {
bool ValidateInterpByCoeffParam(const AsdSip::OpParam::InterpByCoeff& param)
{
    return param.batch > 0 && param.rsNum > 0 && param.totalSubcarrier > 0 && param.interpLength > 0;
}

void ComputeTailBatchSplit(int32_t totalSubcarrier, int32_t cubeCoreNum, int32_t tailBatch, int32_t splitLength,
                           int32_t repeatNum, int32_t& blocksPerBatch, int32_t& blockLength)
{
    if (cubeCoreNum % tailBatch == 0) {
        blocksPerBatch = cubeCoreNum / tailBatch;
    } else {
        // 先扩位再乘/加（issue #859）：totalSubcarrier * tailBatch 与 totalSubcarrier + blockLength - 1
        // 在大 totalSubcarrier 输入下可超过 INT32_MAX，32 位有符号溢出为 UB 且结果错误
        blockLength = static_cast<int32_t>((static_cast<int64_t>(totalSubcarrier) * tailBatch + cubeCoreNum - 1) /
                                           cubeCoreNum);
        blockLength = blockLength > 0 ? blockLength : 1;
        blocksPerBatch = static_cast<int32_t>((static_cast<int64_t>(totalSubcarrier) + blockLength - 1) / blockLength);
    }
    blockLength = (totalSubcarrier + blocksPerBatch - 1) / blocksPerBatch;
    if (blockLength > splitLength) {
        blockLength = splitLength;
    } else {
        blockLength = (blockLength + repeatNum - 1) / repeatNum * repeatNum;
    }
    blockLength = blockLength > 0 ? blockLength : 1;
    blocksPerBatch = (totalSubcarrier + blockLength - 1) / blockLength;
}
} // namespace

AsdSip::AspbStatus InterpByCoeffTiling(const LaunchParam& launchParam, KernelInfo& kernelInfo)
{
    uint8_t* tilingData = kernelInfo.GetTilingHostAddr();
    InterpByCoeffTilingData* tilingDataPtr = reinterpret_cast<AsdSip::InterpByCoeffTilingData*>(tilingData);
    ASDSIP_CHECK(tilingData != nullptr, "tilingDataPtr should not be empty",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    int32_t cubeCoreNum = static_cast<int32_t>(Mki::PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_CUBE));
    if (cubeCoreNum == 0) {
        cubeCoreNum = 1;
    }
    // 核数收敛（issue #733，对齐姊妹算子 interpolation_tiling.cpp 与 cgerc/caxpy 等同款口径）：
    // 宿主入口 asdInterpWithCoeff 按固定 20 核尺寸 advertise 用户工作区
    // （asdInterpWithCoeff.cpp INTERP_WORKSPACE_SIZE = 65536*20*2 字节），框架把调用方
    // 缓冲指针直接透传为内核 scratch；平台报告 cube 核数 > 20 时按实际核数划分
    // ping/pong 区会越过 advertised 缓冲尾部越界写，须按宿主固定口径以 20 收敛
    cubeCoreNum = cubeCoreNum > DEFAULT_CUBE_NUM ? DEFAULT_CUBE_NUM : cubeCoreNum;

    TensorDType inDtype = launchParam.GetInTensor(0).desc.dtype;
    AsdSip::OpParam::InterpByCoeff param = AnyCast<OpParam::InterpByCoeff>(launchParam.GetParam());
    ASDSIP_CHECK(ValidateInterpByCoeffParam(param),
                 "InterpByCoeffTiling invalid param: batch, rsNum, totalSubcarrier and interpLength must be > 0",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    // totalSubcarrier 上限守卫（issue #859）：matSizeN = totalSubcarrier * 2 须在 int32_t 可表达域内
    // （SetShape 为 int32 语义），同时消除大输入下 blockLength/blocksPerBatch 等中间分块运算的
    // 有符号溢出 UB（入参校验仅有下界，无上限时 totalSubcarrier * tailBatch 可超过 INT32_MAX）
    ASDSIP_CHECK(param.totalSubcarrier <= INT32_MAX / 2,
                 "InterpByCoeffTiling invalid param: totalSubcarrier must be <= INT32_MAX/2",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    int32_t tilingKey = 1; // Complex32
    int32_t repeatNum = REPEAT_32;
    int32_t maxBaseN = static_cast<int32_t>(L0_SIZE / BASE_MATMUL_SIZE / sizeof(float)) / (param.rsNum * 2) *
                       BASE_MATMUL_SIZE; // Complex32

    if (inDtype == TensorDType::TENSOR_DTYPE_COMPLEX64) {
        tilingKey = 0;
        repeatNum = REPEAT_64;
        maxBaseN = static_cast<int32_t>(L0_SIZE / BASE_MATMUL_SIZE / (sizeof(float) * 2)) / (param.rsNum * 2) *
                   BASE_MATMUL_SIZE;
    }
    ASDSIP_CHECK(maxBaseN > 0, "maxBaseN must be > 0!", return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);
    int32_t splitN = (param.totalSubcarrier + maxBaseN - 1) / maxBaseN;
    int32_t splitLength = ((param.totalSubcarrier + splitN - 1) / splitN + repeatNum - 1) / repeatNum * repeatNum;

    int32_t batchPerCore = param.batch >= cubeCoreNum ? param.batch / cubeCoreNum : 0;
    int32_t tailBatch = param.batch >= cubeCoreNum ? param.batch % cubeCoreNum : param.batch;
    int32_t blocksPerBatch = 0;
    int32_t blockLength = 0;
    if (tailBatch != 0) {
        ComputeTailBatchSplit(param.totalSubcarrier, cubeCoreNum, tailBatch, splitLength, repeatNum, blocksPerBatch,
                              blockLength);
    }
    // blocksPerBatch * tailBatch 先扩位再比较（issue #859，对齐 !767 修复的 blocksPerLine * tailLines
    // 同款写法）：32 位乘法溢出回绕为负值会使条件误判，下发错误的 SetBlockDim
    int64_t totalTailBlocks = static_cast<int64_t>(blocksPerBatch) * tailBatch;
    int32_t usedCubeCoreNum = (batchPerCore == 0 && totalTailBlocks < cubeCoreNum) ?
                                  static_cast<int32_t>(totalTailBlocks) :
                                  cubeCoreNum;

    // 值初始化整结构（issue #460，对齐已合入值初始化 CleanCode 口径）：reserved 保留
    // 字段随整结构下发设备，未初始化会携带宿主缓冲不确定值上行，赋值前整体清零
    *tilingDataPtr = {};

    tilingDataPtr->batch = param.batch;
    tilingDataPtr->rsNum = param.rsNum;
    tilingDataPtr->totalSubcarrier = param.totalSubcarrier;
    tilingDataPtr->interpLength = param.interpLength;
    tilingDataPtr->batchPerCore = batchPerCore;
    tilingDataPtr->tailBatch = tailBatch;
    tilingDataPtr->splitN = splitN;
    tilingDataPtr->splitLength = splitLength;
    tilingDataPtr->blocksPerBatch = blocksPerBatch;
    tilingDataPtr->blockLength = blockLength;
    tilingDataPtr->usedCubeCoreNum = usedCubeCoreNum;
    tilingDataPtr->workspaceSize = L0_SIZE;
    tilingDataPtr->dataType = tilingKey;
    LogTiling(*tilingDataPtr);
    auto res = InterpByCoeffTCubeTiling(tilingData, tilingKey);
    ASDSIP_CHECK(res, "Failed to execute func InterpByCoeffTCubeTiling!",
                 return AsdSip::ErrorType::ACL_ERROR_INVALID_PARAM);

    uint64_t workspaceSize = static_cast<uint64_t>(L0_SIZE) * static_cast<uint64_t>(usedCubeCoreNum) * 2;
    kernelInfo.SetBlockDim(usedCubeCoreNum);
    kernelInfo.SetTilingId(tilingKey);
    kernelInfo.GetScratchSizes() = {workspaceSize};

    return AsdSip::ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
