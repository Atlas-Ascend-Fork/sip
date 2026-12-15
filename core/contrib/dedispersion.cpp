/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "domain/rs_api.h"
#include "utils/ops_base.h"
#include "utils/op_desc.h"
#include "utils/aspb_status.h"
#include "utils/assert.h"
#include "log/log.h"
#include "utils/common_check.h"
#include "mki/tensor.h"
#include "mki/utils/rt/rt.h"
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "dedispersion.h"

#include <cmath>
#include <memory>
#include <string>

using namespace AsdSip;
using namespace Mki;

namespace AsdSip {

namespace {
constexpr uint64_t DIM_2 = 2;
constexpr uint64_t DIM_1 = 1;

struct DedispersionTensorParam {
    const aclTensor* data;
    const aclTensor* freq;
    const aclTensor* dm;
    aclTensor* out;
};

AspbStatus DedispersionDtypeCheck(const DedispersionTensorParam& param)
{
    auto ret = ErrorType::ACL_ERROR_UNSUPPORTED_DATA_TYPE;
    SIP_OP_CHECK_DTYPE_NOT_MATCH(param.data, aclDataType::ACL_FLOAT, ret);
    SIP_OP_CHECK_DTYPE_NOT_MATCH(param.freq, aclDataType::ACL_FLOAT, ret);
    SIP_OP_CHECK_DTYPE_NOT_MATCH(param.dm, aclDataType::ACL_FLOAT, ret);
    SIP_OP_CHECK_DTYPE_NOT_MATCH(param.out, aclDataType::ACL_FLOAT, ret);
    return ErrorType::ACL_SUCCESS;
}

// 校验张量视图的形状与 stride: kernel 按连续内存解读 data/freq/dm 并直接按 (nDm, nT) 写出 out,
// 形状或 stride 不符会导致 GM 越界写(踩坏相邻内存, 表现为随机精度错/Core Dump),
// 因此必须在公共 API 入口按文档声明的前置条件拦下来。
AspbStatus CheckTensorLayout(const aclTensor* tensor, uint64_t expectRank, const int64_t* expectDims,
                             const int64_t* expectStrides, const char* name)
{
    int64_t* rawDims = nullptr;
    uint64_t rank = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetViewShape(tensor, &rawDims, &rank), "rsDedispersion: aclGetViewShape");
    std::unique_ptr<int64_t[]> dims(rawDims);
    ASDSIP_CHECK(
        rank == expectRank,
        std::string(name) + ": unexpected rank " + std::to_string(rank) + ", expect " + std::to_string(expectRank),
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    for (uint64_t i = 0; i < rank; ++i) {
        ASDSIP_CHECK(dims != nullptr && dims[i] == expectDims[i],
                     std::string(name) + ": dim[" + std::to_string(i) + "]=" +
                         std::to_string(dims == nullptr ? -1 : dims[i]) + ", expect " + std::to_string(expectDims[i]),
                     return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    }

    int64_t* rawStrides = nullptr;
    uint64_t strideRank = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetViewStrides(tensor, &rawStrides, &strideRank),
                                 "rsDedispersion: aclGetViewStrides");
    std::unique_ptr<int64_t[]> strides(rawStrides);
    ASDSIP_CHECK(strideRank == rank, std::string(name) + ": unexpected stride rank " + std::to_string(strideRank),
                 return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    for (uint64_t i = 0; i < rank; ++i) {
        ASDSIP_CHECK(strides != nullptr && strides[i] == expectStrides[i],
                     std::string(name) + ": stride[" + std::to_string(i) +
                         "]=" + std::to_string(strides == nullptr ? -1 : strides[i]) + ", expect " +
                         std::to_string(expectStrides[i]) + " (non-contiguous tensor is not supported)",
                     return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    }
    return ErrorType::ACL_SUCCESS;
}

AspbStatus DedispersionShapeCheck(const DedispersionTensorParam& param, int64_t nF, int64_t nT, int64_t nDm)
{
    const int64_t dataDims[DIM_2] = {nF, nT};
    const int64_t dataStrides[DIM_2] = {nT, 1};
    auto ret = CheckTensorLayout(param.data, DIM_2, dataDims, dataStrides, "rsDedispersion data");
    if (ret != ErrorType::ACL_SUCCESS) {
        return ret;
    }

    const int64_t freqDims[DIM_1] = {nF};
    const int64_t freqStrides[DIM_1] = {1};
    ret = CheckTensorLayout(param.freq, DIM_1, freqDims, freqStrides, "rsDedispersion freq");
    if (ret != ErrorType::ACL_SUCCESS) {
        return ret;
    }

    const int64_t dmDims[DIM_1] = {nDm};
    const int64_t dmStrides[DIM_1] = {1};
    ret = CheckTensorLayout(param.dm, DIM_1, dmDims, dmStrides, "rsDedispersion dm");
    if (ret != ErrorType::ACL_SUCCESS) {
        return ret;
    }

    const int64_t outDims[DIM_2] = {nDm, nT};
    const int64_t outStrides[DIM_2] = {nT, 1};
    return CheckTensorLayout(param.out, DIM_2, outDims, outStrides, "rsDedispersion out");
}
} // namespace

AspbStatus rsDedispersion(const aclTensor* data, const aclTensor* freq, const aclTensor* dm, aclTensor* out,
                          float timeReso, float downTimeRate, void* stream, void* workSpace)
{
    DedispersionTensorParam param{data, freq, dm, out};
    auto ret = DedispersionDtypeCheck(param);
    if (ret != ErrorType::ACL_SUCCESS) {
        return ret;
    }

    // data: (nF, nT); freq: (nF); dm: (nDm); out: (nDm, nT)
    int64_t* dataDims = nullptr;
    uint64_t dataDimsNum = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(data, &dataDims, &dataDimsNum),
                                 "rsDedispersion: aclGetStorageShape(data)");
    if (dataDimsNum != DIM_2) {
        delete[] dataDims;
        dataDims = nullptr;
        ASDSIP_ELOG(ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH) << "Dedispersion data tensor must be 2-dimensional.";
        return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH;
    }
    const int64_t nF = dataDims[0];
    const int64_t nT = dataDims[1];
    delete[] dataDims;
    dataDims = nullptr;

    int64_t* freqDims = nullptr;
    uint64_t freqDimsNum = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(freq, &freqDims, &freqDimsNum),
                                 "rsDedispersion: aclGetStorageShape(freq)");
    const int64_t nFreq = (freqDimsNum == 0) ? 0 : freqDims[freqDimsNum - 1];
    delete[] freqDims;
    freqDims = nullptr;

    int64_t* dmDims = nullptr;
    uint64_t dmDimsNum = 0;
    CHECK_STATUS_WITH_ACL_RETURN(aclGetStorageShape(dm, &dmDims, &dmDimsNum), "rsDedispersion: aclGetStorageShape(dm)");
    const int64_t nDm = (dmDimsNum == 0) ? 0 : dmDims[dmDimsNum - 1];
    delete[] dmDims;
    dmDims = nullptr;

    ASDSIP_CHECK(nF > 0 && nT > 0 && nDm > 0 && nFreq == nF,
                 "rsDedispersion: invalid shape, require nF,nT,nDm>0 and freq.numel==nF",
                 return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);

    ret = DedispersionShapeCheck(param, nF, nT, nDm);
    if (ret != ErrorType::ACL_SUCCESS) {
        return ret;
    }

    // kernel 内时间索引 rel/end/start 按 int32 运算: nT 超过 2^30 时 rel = t0 + off 可达 2nT-2,
    // 越过 INT32_MAX 产生有符号溢出(UB)。此处与 tiling 侧保持同一上界, 在入口(纯元数据)即拒绝,
    // 不依赖设备访问。
    constexpr int64_t MAX_NT_FOR_INT32_INDEX = 1LL << 30;
    ASDSIP_CHECK(nT <= MAX_NT_FOR_INT32_INDEX, "rsDedispersion: nT must be <= 2^30 (int32 index range)",
                 return ErrorType::ACL_ERROR_INVALID_PARAM);

    // timeReso 参与 kernel 的除法(偏移公式分母), 0/inf/NaN 会让偏移算出 inf/NaN 再截断成整型(未定义行为);
    // downTimeRate 文档约定 <=0 时按 1 处理, 这里真正归一化后再下发。
    ASDSIP_CHECK(std::isfinite(timeReso) && timeReso > 0.0f, "rsDedispersion: timeReso must be > 0 and finite",
                 return ErrorType::ACL_ERROR_OP_INPUT_NOT_MATCH);
    const float dtr = (std::isfinite(downTimeRate) && downTimeRate > 0.0f) ? downTimeRate : 1.0f;

    OpDesc opDesc;
    opDesc.opName = "DedispersionOperation";
    AsdSip::OpParam::Dedispersion opParam;
    opParam.timeReso = timeReso;
    opParam.downTimeRate = dtr;
    opDesc.specificParam = opParam;
    ASDSIP_LOG(DEBUG) << "OpDesc: " << opDesc.opName << "; OpDesc info: " << opParam.ToString();

    SVector<aclTensor*> inTensors{const_cast<aclTensor*>(data), const_cast<aclTensor*>(freq),
                                  const_cast<aclTensor*>(dm)};
    SVector<aclTensor*> outTensors{out};

    Mki::Status status = RunAsdOpsV2(stream, opDesc, inTensors, outTensors, (uint8_t*)workSpace);
    ASDSIP_ECHECK(status.Ok(), status.Message(), ErrorType::ACL_ERROR_INTERNAL_ERROR);

    ASDSIP_LOG(INFO) << "Execute dedispersion success.";
    return ErrorType::ACL_SUCCESS;
}

AspbStatus rsDedispersionGetWorkspaceSize(size_t& workspaceSize)
{
    // 输出按 (DM 组 × 时间片) 唯一归属, 每个输出元素只由一个 block 写 => 不需要 workspace
    workspaceSize = 0;
    return ErrorType::ACL_SUCCESS;
}
} // namespace AsdSip
