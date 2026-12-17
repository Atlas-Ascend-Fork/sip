/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <mki/base/operation_base.h>
#include <mki/utils/platform/platform_info.h>
#include <mki_loader/op_register.h>
#include "params/fft_c2c_stage_schedule.h"
#include "params/fft_c2c_whole_plan.h"
#include "params/fft_mixed_common.h"
#include "utils/assert.h"

namespace AsdSip {
using namespace Mki;
using namespace OpParam;

static bool UsesStandaloneR2C(const FftMixedCommon& p)
{
    return p.pass == MixedCommonPass::Real && !p.inverse && p.cubeTailAllowed && !p.real2dAxis && !p.complex2dAxis;
}

static bool UsesStandaloneC2RStages(const FftMixedCommon& p)
{
    return p.pass == MixedCommonPass::Hermitian && p.inverse && p.cubeTailAllowed && !p.real2dAxis && !p.complex2dAxis;
}

class FftMixedCommonOperation : public OperationBase {
public:
    explicit FftMixedCommonOperation(const std::string& name) noexcept : OperationBase(name) {}
    int64_t GetInputNum(const Any& p) const override { return p.Type() == typeid(FftMixedCommon) ? 2 : 0; }
    Kernel* GetBestKernel(const LaunchParam& p) const override
    {
        return IsConsistent(p) && p.GetParam().Type() == typeid(FftMixedCommon) ?
                   GetKernelByName(UseMixedCubeTail(AnyCast<FftMixedCommon>(p.GetParam())) ? "FftCubeTailKernel" :
                                                                                             "FftMixedCommonKernel") :
                   nullptr;
    }

protected:
    Status InferShapeImpl(const LaunchParam& launch, SVector<Tensor>& outputs) const override
    {
        ASDSIP_CHECK(
            launch.GetParam().Type() == typeid(FftMixedCommon) && launch.GetInTensorCount() == 2 && outputs.size() == 1,
            "Invalid FFT mixed common arguments", return Status::FailStatus(ERROR_INFERSHAPE_ERROR));
        const auto& p = AnyCast<FftMixedCommon>(launch.GetParam());
        ASDSIP_CHECK(ValidMixedCommon(p), "Invalid FFT mixed common shape/pass",
                     return Status::FailStatus(ERROR_INFERSHAPE_ERROR));
        outputs[0].desc = {TENSOR_DTYPE_FLOAT, TENSOR_FORMAT_ND, {MixedCommonStorageFloats(p, true)}, {}, 0};
        return Status::OkStatus();
    }
};

class FftMixedCommonKernel : public KernelBase {
public:
    FftMixedCommonKernel(const std::string& name, const BinHandle* handle) noexcept : KernelBase(name, handle) {}
    bool CanSupport(const LaunchParam& launch) const override
    {
        if (PlatformInfo::Instance().GetPlatformType() != PlatformType::ASCEND_950 ||
            launch.GetParam().Type() != typeid(FftMixedCommon) || launch.GetInTensorCount() != 2 ||
            launch.GetOutTensorCount() != 1)
            return false;
        const auto& p = AnyCast<FftMixedCommon>(launch.GetParam());
        if (SelectMixedCommonTile(p).rows == 0)
            return false;
        for (int i = 0; i < 3; ++i) {
            const auto& t = i == 2 ? launch.GetOutTensor(0) : launch.GetInTensor(i);
            const int64_t count = i == 1 ? MixedCommonCoeffFloats(p) : MixedCommonStorageFloats(p, i == 2);
            if (count < 0)
                return false;
            if (t.desc.dtype != TENSOR_DTYPE_FLOAT || !t.IsContiguous() || t.desc.offset != 0 ||
                t.desc.dims.size() != 1 || t.desc.dims[0] != count)
                return false;
        }
        return true;
    }
    uint64_t GetTilingSize(const LaunchParam& launch) const override
    {
        const auto& p = AnyCast<FftMixedCommon>(launch.GetParam());
        if (p.pass == MixedCommonPass::Hermitian || UsesStandaloneR2C(p)) {
            const int64_t aiv = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR);
            return sizeof(C2RVecTiling) + std::min(p.rows, aiv) * sizeof(C2RVecBlock);
        }
        return p.pass == MixedCommonPass::Complex ? sizeof(C2CFusedTiling) : sizeof(MixedCommonTiling);
    }
    Status InitImpl(const LaunchParam& launch) override
    {
        ASDSIP_CHECK(CanSupport(launch), "Unsupported FFT mixed common pass",
                     return Status::FailStatus(ERROR_INVALID_VALUE));
        const auto& p = AnyCast<FftMixedCommon>(launch.GetParam());
        const auto initial = SelectCubeTail(p);
        const bool cubeTail = initial.tail != 0;
        const int64_t cores = PlatformInfo::Instance().GetCoreNum(cubeTail ? CoreType::CORE_TYPE_CUBE :
                                                                             CoreType::CORE_TYPE_VECTOR);
        ASDSIP_CHECK(cores > 0 && kernelInfo_.GetTilingHostAddr(), "Missing AIV/tiling",
                     return Status::FailStatus(ERROR_INVALID_VALUE));
        auto& tiling = *reinterpret_cast<MixedCommonTiling*>(kernelInfo_.GetTilingHostAddr());
        ASDSIP_CHECK(BuildMixedCommonTiling(p, tiling), "Invalid mixed common factor plan",
                     return Status::FailStatus(ERROR_INVALID_VALUE));
        const bool complex = p.pass == MixedCommonPass::Complex;
        const bool forward = UsesStandaloneR2C(p);
        const bool pairedReal = cubeTail && (UsesStandaloneC2RStages(p) || forward);
        const int aiv = (complex || pairedReal) ? PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR) : 0;
        const int aic = cubeTail ? int(cores) : 0;
        const uint64_t l1Bytes = IndependentC2C(p) && initial.kBlocks > 1 ? PlatformInfo::Instance().GetL1Size() : 0;
        const auto whole = BuildWholeC2CPlan(p, initial, aiv, aic, l1Bytes);
        auto cube = whole.cube;
        ConfigureWholeCube(tiling, whole);
        if (forward) {
            const int vectors = cubeTail ? std::min(aiv, 2 * aic) : int(cores);
            ASDSIP_CHECK(vectors > 0, "Missing real FFT vectors", return Status::FailStatus(ERROR_INVALID_VALUE));
            BalanceR2CCube(p, vectors, cube, tiling);
            ScheduleR2CRows(tiling, vectors);
        }
        const bool ordered = !p.alignedComplexRows && CanOrderC2CStores(p, cubeTail, aiv, aic);
        if (ordered)
            tiling.rowGroup = 1;
        const int group = (cubeTail ? 2 : 1) * tiling.rowGroup;
        const int64_t blocks = (complex || pairedReal) ? C2CRowBlockCount(p.rows, cubeTail, aiv, aic, tiling.rowGroup) :
                                                         std::min(cores, (p.rows + group - 1) / group);
        ASDSIP_CHECK(blocks > 0, "Missing FFT core resources", return Status::FailStatus(ERROR_INVALID_VALUE));
        if (p.pass == MixedCommonPass::Complex && !cube.direct) {
            C2CRowSchedule row;
            row.tiling = tiling;
            row.cube = cube;
            row.tile = SelectMixedCommonTile(p);
            row.blocks = int(blocks);
            auto& fused = *reinterpret_cast<C2CFusedTiling*>(kernelInfo_.GetTilingHostAddr());
            ASDSIP_CHECK(BuildC2CFusedSchedule(row, fused), "Invalid C2C fused schedule",
                         return Status::FailStatus(ERROR_INVALID_VALUE));
            ASDSIP_CHECK(ConfigureCubeRows(fused.schedule, whole), "C2C tile exceeds local memory",
                         return Status::FailStatus(ERROR_INVALID_VALUE));
        }
        int vecKey = cubeTail ? 0 : SelectMixedCommonTile(p).key;
        if (!cubeTail && (p.pass == MixedCommonPass::Hermitian || forward)) {
            auto& real = *reinterpret_cast<C2RVecTiling*>(kernelInfo_.GetTilingHostAddr());
            const auto tile = SelectMixedCommonTile(p);
            const C2RVecPolicy policy{};
            const bool standalone = forward || UsesStandaloneC2RStages(p);
            vecKey = BuildC2RVecSchedule(real, tile, static_cast<int>(blocks), standalone,
                                         (forward || (standalone && blocks == cores)) ? &policy : nullptr);
        }
        kernelInfo_.SetBlockDim(blocks);
        int cubeOffset = (p.pass == MixedCommonPass::Complex && !cube.direct) ? 1000 : 0;
        if (pairedReal) {
            auto& real = *reinterpret_cast<C2RCubeTiling*>(kernelInfo_.GetTilingHostAddr());
            if (forward) {
                real.stageModes = R2CCubeModes(tiling, cube);
            } else {
                const bool paired = PairShortHermitianRows(p, cube, static_cast<int>(blocks), tiling);
                real.stageModes = C2RStageModes(tiling, tiling.rowsPerAivTile, paired);
            }
            // Lower offsets already encode C2C ordered stores and cached weights.
            cubeOffset = 10000;
        }
        const int key = cubeTail ? cube.TilingKey() + cubeOffset : vecKey;
        kernelInfo_.SetTilingId(C2CWholeKernelKey(key, whole, ordered));
        kernelInfo_.SetLocalMemorySize(0);
        kernelInfo_.GetScratchSizes() = {0};
        return Status::OkStatus();
    }
};
class FftCubeTailKernel : public FftMixedCommonKernel {
public:
    using FftMixedCommonKernel::FftMixedCommonKernel;
    uint64_t GetTilingSize(const LaunchParam& launch) const override
    {
        const auto& p = AnyCast<FftMixedCommon>(launch.GetParam());
        if (UsesStandaloneC2RStages(p) || UsesStandaloneR2C(p))
            return sizeof(C2RCubeTiling);
        return p.pass == MixedCommonPass::Complex ? sizeof(C2CFusedTiling) : sizeof(MixedCommonTiling);
    }
};
REG_KERNEL_BASE(FftCubeTailKernel);
REG_OPERATION(FftMixedCommonOperation);
REG_KERNEL_BASE(FftMixedCommonKernel);
} // namespace AsdSip
