/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <mki/utils/platform/platform_info.h>
#include <mki/utils/rt/rt.h>
#include "fftoperation/fft_operation.h"
#include "params/fft_mixed_common.h"

namespace AsdSip::fft2d {
enum class Mode {
    RowTranspose,
    Single,
    Direct,
    RowGrouped,
    Grouped,
    Finish,
    RowPrefetch,
    Columns,
    CubeFinish,
    AxisOnly
};

extern "C" void launch_fft2d_cube(int blocks, void* stream, float* x, float* y, float* tw,
                                  OpParam::MixedCommonTiling* params, int m, int cols, int lanes, int width, int outer,
                                  bool prefetch, bool fold);
extern "C" void launch_fft2d_rows(int blocks, void* stream, float* x, float* y, float* tw, float* scratch, int n,
                                  int batch);
extern "C" void launch_fft2d_horizontal(int blocks, void* stream, float* x, float* y, float* tw, int m, int r,
                                        bool inverse, int prefetchRows, int rootBytes, int height, int columnR,
                                        int batch);
extern "C" void launch_fft2d_columns(int blocks, void* stream, float* x, float* y, float* tw, int m, int r,
                                     bool grouped, bool inverse, int width, int cols, int batch, int inner);
extern "C" void launch_fft2d_finish(int blocks, void* stream, float* x, float* y, float* tw, int m, int r, int tile,
                                    int rootBytes, int cols, int batch);
extern "C" void launch_fft2d_full_columns(int blocks, void* stream, float* x, float* y, float* tw, int r, int rootBytes,
                                          int cols, int batch);

inline constexpr int VECTOR_RADICES[] = {19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61};

inline bool SupportsStripeRadix(int r)
{
    if (r >= 3 && r <= 17 && r % 2)
        return true;
    for (int radix : VECTOR_RADICES) {
        if (r == radix)
            return true;
    }
    return false;
}

// The odd part of M must still fit in the local odd butterfly.
// Keep the short 32 x 51 direct Cube plan on the two original axes.
inline int ColumnRadix(int n)
{
    if (n <= 512 || n > 8192 || n % 32)
        return 0;
    const int power = n & -n;
    const int odd = n / power;
    // R is the outer prime. The remaining odd prefix uses one local stage.
    for (int r : VECTOR_RADICES) {
        if (odd % r == 0 && odd / r <= 15)
            return r;
    }
    if (odd == 27)
        return 9;
    if (odd == 51 && power >= 64)
        return 17;
    if (odd % 11 == 0 && odd / 11 <= 15)
        return 11;
    if (odd % 13 == 0 && odd / 13 <= 15)
        return 13;
    return 0;
}

// Signed coefficients for the positive frequencies, including the DC row.
inline int PairTableFloats(int r)
{
    const int half = r / 2;
    // One float pair per coefficient. Keep the DMA length 32-byte aligned.
    return r > 17 ? (2 * half * (half + 1) + 7) / 8 * 8 : 0;
}

inline int FinishWidth(int n, int r, int aiv = 0, int cols = 0, int batch = 1, bool halfSpectrum = false)
{
    const int room = OpParam::MIXED_ARENA_FLOATS - 2 * n - PairTableFloats(r);
    const int capacity = room / (6 * r);
    const int m = batch * (n / r);
    if (!cols)
        cols = n;
    if (r > 17 && m >= aiv && capacity >= 64)
        return std::min(256, capacity / 64 * 64);
    // With fewer prefix frequencies than AIVs, balance the last wave.
    const int limit = capacity >= 512 ? 512 : (capacity >= 256 ? 256 : capacity / 32 * 32);
    if (limit > 0 && m < aiv && aiv % m == 0) {
        const int perWave = aiv / m;
        const int groups = ((cols + limit * perWave - 1) / (limit * perWave)) * perWave;
        const int tile = ((cols + 32 * groups - 1) / (32 * groups)) * 32;
        // Rounding a stripe up to a SIMD vector can remove a whole job.
        // Use paired vectors when they restore full waves and lower the
        // maximum number of columns assigned to one AIV.
        if (halfSpectrum && r > 17 && tile > 64) {
            const int stripes = (cols + tile - 1) / tile;
            const int pairs = (cols + 63) / 64;
            const int waves = (stripes + perWave - 1) / perWave;
            if (stripes % perWave && pairs % perWave == 0 && (pairs / perWave) * 64 < waves * tile)
                return 64;
        }
        return tile;
    }
    return limit;
}

inline bool UseFullColumns(int n, int r, int aiv, int cols, int batch)
{
    // 32 frequencies x 8 columns fill a block. Avoid a lightly loaded
    // final wave when the narrower GM accesses cannot be amortized.
    constexpr int width = 8;
    if (aiv <= 0 || n != 32 * r || (r != 19 && r != 23 && r != 29 && r != 31))
        return false;
    if (cols % width)
        return false;
    const int tail = batch * (cols / width) % aiv;
    return (tail == 0 || 4 * tail >= 3 * aiv) &&
           (6 * width + 2) * n + PairTableFloats(r) <= OpParam::MIXED_ARENA_FLOATS;
}

inline int ColumnWidth(Mode mode, int n, int r, int cols = 0, int batch = 1, int aiv = 0)
{
    if (mode == Mode::Single) {
        // Once batches alone fill the AIVs, fewer column passes can pay for a wider last tile.
        if (aiv > 0 && batch >= aiv) {
            const int base = (cols + 7) / 8 * 8;
            for (int width : {64, 32, 16}) {
                const int padded = (cols + width - 1) / width * width;
                if (cols > width / 2 && 3 * padded <= 4 * base && (2 + 6 * width) * n <= OpParam::MIXED_ARENA_FLOATS)
                    return width;
            }
        }
        return 8;
    }
    if (mode == Mode::Columns)
        return 8;
    const int m = n / r;
    for (int width : {64, 32, 16, 8}) {
        if ((2 + 6 * width) * m > OpParam::MIXED_ARENA_FLOATS)
            continue;
        // Rectangles need not divide the column tile. Keep extra UB work below 1/8.
        const int pitch = cols ? cols : n;
        const int padded = (pitch + width - 1) / width * width;
        if (width == 8 || padded == pitch || (padded - pitch) * 8 <= pitch)
            return width;
    }
    return 0;
}

inline bool VectorRow(int m, int r, int rows)
{
    if (r <= 17 || m < 64 || m / (m & -m) > 15)
        return false;
    if (m % 64 == 0)
        return true;
    // Without a full pair of vectors per iteration, retain the 1D row
    // transform for large tails or a direct Cube. Columns stay fused.
    if (r >= 41)
        return false;
    const int n = m * r;
    const OpParam::FftMixedCommon p{n, rows, OpParam::MixedCommonPass::Complex, false, false, true, true, false, true};
    return !OpParam::SelectCubeTail(p).direct;
}

inline int RowTile(Mode mode, int n, int r)
{
    // The local odd stage has M independent butterflies per row.
    // Pair full adjacent output rows when they fill one SIMT block.
    constexpr int threads = 256;
    return mode == Mode::RowPrefetch && r <= 17 && 2 * (n / r) == threads ? 2 : 1;
}

inline int ArenaFloats(Mode mode, int n, int r, int tile)
{
    const int m = n / r;
    if (mode == Mode::Columns)
        return (2 + 6 * tile) * n + PairTableFloats(r);
    if (mode == Mode::RowTranspose)
        return 18 * n;
    if (mode == Mode::RowGrouped)
        return 6 * n + PairTableFloats(r);
    if (mode == Mode::RowPrefetch)
        return (2 + 6 * tile) * n + PairTableFloats(r);
    if (mode == Mode::Finish)
        return 2 * n + PairTableFloats(r) + 6 * r * tile;
    return 2 * m + (mode == Mode::Single && tile == 8 ? 4 : 6) * tile * m;
}

inline bool Fits(Mode mode, int n, int r)
{
    const int tile = mode == Mode::Finish      ? FinishWidth(n, r) :
                     mode == Mode::RowPrefetch ? RowTile(mode, n, r) :
                                                 ColumnWidth(mode, n, r);
    return tile > 0 && ArenaFloats(mode, n, r, tile) <= OpParam::MIXED_ARENA_FLOATS;
}

// H is the transform length down a column. W is the GM pitch, in complex points.
// Keep the two factorizations separate even when both axes use stripe kernels.
struct Matrix {
    int h, w, batch;
    bool halfSpectrum = false;
};

struct StripePlan {
    Matrix shape{};
    OpParam::CubeTailPlan cube{}, inner{};
    int outer = 1;
    bool foldPrefix = false;
    int columnR = 0;
    int rowR = 0;
    Mode column = Mode::Direct;
    Mode row = Mode::RowGrouped;
};

// Factor the odd part of a column prefix into at most two local stages.
// A factor of one means that no intermediate butterfly is needed.
inline int InteriorFactor(int odd)
{
    if (odd <= 17)
        return 1;
    for (int f : {7, 5, 3}) {
        if (odd % f == 0 && odd / f <= 17)
            return f;
    }
    return 0;
}

inline int ColumnFactor(int h)
{
    if (h % 32 == 0 && h > 512) {
        const int old = ColumnRadix(h);
        if (old)
            return old;
    }
    const int odd = h / (h & -h);
    if (odd == 1 && h > 512)
        return 0;
    if (InteriorFactor(odd) && h <= OpParam::MIXED_ARENA_FLOATS / 34)
        return 1;
    // Keep the short odd prefix local and distribute the outer residues.
    // The last kernel has a separate butterfly for each supported R.
    for (int r : {61, 59, 53, 47, 43, 41, 37, 31, 29, 23, 19, 17, 15, 13, 11, 9, 7, 5, 3}) {
        if (odd % r == 0 && InteriorFactor(odd / r) && Fits(Mode::Direct, h, r) && Fits(Mode::Finish, h, r))
            return r;
    }
    return 0;
}

// Only try the extra local factors once the existing column plan has been ruled out.
inline int CubeInner(int odd)
{
    const int f = InteriorFactor(odd);
    if (f)
        return f;
    for (int d : {9, 11, 13, 15, 17}) {
        if (odd % d == 0 && odd / d <= 17)
            return d;
    }
    return 0;
}

// Cube sees one Q-point transform per column, with one output column reserved for DC.
// Single-panel jobs consume L1 slot zero. Multi-panel jobs keep both stages in L0A.
inline int ColumnCubeArena(const OpParam::CubeTailPlan& c, int h)
{
    const int fragment = 2 * c.lanes * c.width;
    const int result = 3 * ((2 * c.tail + 511) / 512 * 512) + 2 * fragment;
    const int input = 2 * c.lanes * (c.tail + 1);
    const int extra = input > result ? input : 0;
    return result + 2 * c.outBlocks * fragment + OpParam::CubeWeightOffset(h) + extra;
}

// Single-panel plans retain the DC row in the first slot. Only the
// transformed data needs a second slot, immediately after the roots.
inline int PrefetchFloats(const OpParam::CubeTailPlan& c, int h)
{
    const bool wide = c.lanes == 128 && c.width == 32 && c.tail >= 53 && h == 32 * c.tail;
    if (c.kBlocks != 1 || c.outBlocks != 1 || (!wide && !(c.lanes == 64 && c.width >= 48)))
        return 0;
    const int next = 2 * c.lanes * c.tail;
    return ColumnCubeArena(c, h) + next <= OpParam::MIXED_ARENA_FLOATS ? next : 0;
}

inline OpParam::CubeTailPlan CubePanel(int q)
{
    const int panels = q <= 127 ? 1 : 2;
    const int t = ((q / 2 + 1 + 16 * panels - 1) / (16 * panels)) * 16;
    return {q, 32 / panels, t, panels, panels};
}

inline void WidenStripe(OpParam::CubeTailPlan& c, const Matrix& s, int aiv, int power = 1)
{
    if (c.kBlocks > 1)
        return;
    // Keep the whole AIV tile in L0A. One L1 slot carries the two stages
    // of both AIVs, so 32 * lanes * width must fit below the weight offset at 128 KiB.
    const int groups = s.batch * (s.h / (power * c.tail));
    for (int j : {128, 64}) {
        const int columns = j / power;
        if (j * c.width <= 4096 && s.w > columns / 2 && groups * ((s.w + columns - 1) / columns) >= aiv) {
            c.lanes = j;
            return;
        }
    }
    if (power > 1)
        c.lanes = 64;
}

// Keep the shortest legal outer factor. Only use a second Cube stage
// when there is no short local vector prefix for any single Cube tail.
inline bool PlanColumnCube(StripePlan& plan, int aiv)
{
    const int h = plan.shape.h, odd = h / (h & -h);
    for (int q = 19; q <= 255 && q <= odd; q += 2) {
        if (odd % q || !CubeInner(odd / q) || !Fits(Mode::Direct, h, q))
            continue;
        // Smooth lengths already have short 1D butterflies. Avoid a narrow
        // prefix stripe or two long local stages before a small Cube tail.
        int left = odd;
        for (int d : {3, 5, 7})
            while (left % d == 0)
                left /= d;
        if (left == 1 && (h / q >= 128 || CubeInner(odd / q) > 7))
            return false;
        plan.cube = CubePanel(q);
        WidenStripe(plan.cube, plan.shape, aiv);
        return ColumnCubeArena(plan.cube, h) <= OpParam::MIXED_ARENA_FLOATS;
    }
    // Fold the short power of two into the first panel, avoiding a third pass.
    const int power = h / odd;
    if (power > 8 || odd < 19 * 19)
        return false;
    for (int inner = 19; inner * inner <= odd; inner += 2) {
        if (odd % inner || odd / inner > 255)
            continue;
        const int outer = odd / inner;
        // The extra in-tile radix reduces the useful column width. Keep the
        // 1D Vec implementation when both odd radices fit its small stages.
        if (power > 1 && outer <= 23)
            return false;
        plan.cube = CubePanel(outer);
        plan.inner = CubePanel(inner);
        WidenStripe(plan.cube, plan.shape, aiv);
        WidenStripe(plan.inner, plan.shape, aiv, power);
        return ColumnCubeArena(plan.inner, h / outer) <= OpParam::MIXED_ARENA_FLOATS &&
               ColumnCubeArena(plan.cube, h) <= OpParam::MIXED_ARENA_FLOATS;
    }
    return false;
}

inline void ColumnWeights(std::vector<float>& tw, int h, const OpParam::CubeTailPlan& c)
{
    const int half = c.tail / 2, t = c.width;
    const int size = c.kBlocks * c.outBlocks * t * t;
    const int offset = OpParam::CubeWeightOffset(h);
    tw.resize(offset + 2 * size, 0.0f);
    for (int i = 1; i <= half; ++i) {
        for (int col = 0; col <= half; ++col) {
            const int panel = col / t * c.kBlocks + (i - 1) / t;
            const int index = offset + (panel * t + (i - 1) % t) * t + col % t;
            const int root = 2 * (h / c.tail) * ((i * (col + 1)) % c.tail);
            tw[index] = col == half ? 1.0f : tw[root];
            tw[index + size] = col == half ? 0.0f : -tw[root + 1];
        }
    }
}

// A real transform supplies a compact half spectrum. Its rows have
// already been transformed (R2C), or must be transformed last (C2R).
inline bool PlanStripes(StripePlan& plan, int64_t h, int64_t w, int64_t batch, int aiv, bool columnsOnly = false)
{
    // Bound every interleaved float index and every derived batch before narrowing.
    if (aiv <= 0 || h < 1 || h > 8192 || w < 1 || w > 8192 || batch < 1 || batch > INT32_MAX / (2 * h * w))
        return false;
    plan = {};
    plan.shape = {int(h), int(w), int(batch), columnsOnly};
    if (h == 1 || w == 1) {
        plan.column = Mode::AxisOnly;
        return true;
    }
    const bool oldGrid = h == w && h % 32 == 0 && (h & (h - 1));
    if (!columnsOnly && oldGrid && h <= 256) {
        plan.columnR = 1;
        plan.row = Mode::RowTranspose;
        return true;
    }
    int r = ColumnFactor(int(h));
    // A long vector butterfly can use a single 128-column Cube panel.
    // Require another wave to prefetch and at most 1/8 padding overhead.
    if (columnsOnly && r >= 53 && h == 32 * r) {
        auto candidate = CubePanel(r);
        WidenStripe(candidate, plan.shape, aiv);
        const int stripes = (int(w) + candidate.lanes - 1) / candidate.lanes;
        if (candidate.lanes == 128 && 32 * batch * stripes > aiv && (stripes * candidate.lanes - w) * 8 <= w &&
            PrefetchFloats(candidate, int(h)))
            plan.cube = candidate;
    }
    if (!r) {
        if (!PlanColumnCube(plan, aiv))
            return false;
        r = plan.cube.tail;
    }
    // One Stockham stage can feed the entire panel from UB. Keep at
    // least eight adjacent complex values in every full DMA burst.
    if (columnsOnly && plan.cube.tail && !plan.inner.tail && plan.cube.kBlocks == 1) {
        const int m = int(h) / r;
        const int lanes = plan.cube.lanes;
        plan.foldPrefix = (m == 2 || m == 4 || m == 8) && (lanes == 32 || lanes == 64) && plan.cube.width >= 48 &&
                          lanes >= 8 * m && w >= 8;
    }
    plan.columnR = r;
    const int rowR = columnsOnly ? 0 : ColumnRadix(int(w));
    if (rowR && !plan.inner.tail) {
        const int prefix = int(w) / rowR;
        const OpParam::FftMixedCommon p{w,     batch * h, OpParam::MixedCommonPass::Complex, false, false, true, true,
                                        false, true};
        const bool small = rowR != 9 && rowR <= 17 && prefix >= 128 && !OpParam::SelectCubeTail(p).direct;
        if ((small || VectorRow(prefix, rowR, int(batch * h))) && Fits(Mode::RowGrouped, int(w), rowR)) {
            plan.rowR = rowR;
            if (Fits(Mode::RowPrefetch, int(w), rowR))
                plan.row = Mode::RowPrefetch;
        }
    }
    if (r == 1)
        plan.column = Mode::Single;
    else if (!plan.rowR && UseFullColumns(int(h), r, aiv, int(w), int(batch)))
        plan.column = Mode::Columns;
    else
        plan.column = plan.rowR ? Mode::Grouped : Mode::Direct;
    return true;
}

class StripeOp final : public FftOperation {
public:
    StripeOp(Mode mode, const StripePlan& plan, bool inverse)
        : mode_(mode),
          shape_(plan.shape),
          columnR_(plan.columnR),
          cube_(plan.cube),
          outer_(plan.outer),
          fold_(plan.foldPrefix),
          inverse_(inverse)
    {
        const bool horizontal = mode == Mode::RowGrouped || mode == Mode::RowPrefetch;
        n_ = horizontal ? shape_.w : shape_.h;
        r_ = horizontal ? plan.rowR : columnR_;
    }
    ~StripeOp() override
    {
        if (params_)
            Mki::MkiRtMemFreeDevice(params_);
        if (tw_)
            Mki::MkiRtMemFreeDevice(tw_);
    }

    bool init() override
    {
        using namespace Mki;
        if (n_ < 2 || r_ <= 0 || n_ % r_ || columnR_ <= 0 || shape_.h % columnR_)
            return false;
        const int m = n_ / r_;
        const int aiv = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR);
        const bool horizontal = mode_ == Mode::RowGrouped || mode_ == Mode::RowPrefetch;
        const bool cube = mode_ == Mode::CubeFinish;
        const bool finish = mode_ == Mode::Finish || cube;
        const bool rows = mode_ == Mode::RowTranspose;
        const bool full = mode_ == Mode::Columns;
        const int odd = m / (m & -m);
        if (aiv <= 0 || (!cube && !CubeInner(odd)) || (horizontal && (odd > 15 || m % 32)))
            return false;
        // Reject uninstantiated launch variants while the caller can still
        // discard both stages and rebuild the contiguous axes.
        if ((horizontal || mode_ == Mode::Finish) && !SupportsStripeRadix(r_))
            return false;
        if (rows && ((odd != 3 && odd != 5 && odd != 7) || (m / odd != 32 && m / odd != 64)))
            return false;
        const int length = finish || horizontal || full ? n_ : m;
        tile_ = rows       ? 4 :
                horizontal ? RowTile(mode_, n_, r_) :
                cube       ? ((fold_ || outer_ > 1) ? cube_.lanes / m : cube_.lanes) :
                finish     ? FinishWidth(n_, r_, aiv, shape_.w, shape_.batch, shape_.halfSpectrum) :
                             ColumnWidth(mode_, n_, r_, shape_.w, shape_.batch, aiv);
        // Two-row prefetch must not cross a vertical residue or a batch boundary.
        if (horizontal && (shape_.h / columnR_) % 2)
            tile_ = 1;
        // Finish rounds the last stripe up to a full 32-complex vector.
        if (mode_ == Mode::Finish && tile_ % 32)
            return false;
        int arena = cube ? ColumnCubeArena(cube_, n_) : ArenaFloats(mode_, n_, r_, tile_);
        if (tile_ <= 0 || arena > OpParam::MIXED_ARENA_FLOATS)
            return false;
        const int stripes = (shape_.w + tile_ - 1) / tile_;
        const int jobs = rows || horizontal ? shape_.h / tile_ :
                         finish             ? ((fold_ || outer_ > 1) ? 1 : m) * stripes :
                                              (full ? 1 : r_) * stripes;
        blocks_ = std::min(aiv, shape_.batch * jobs);
        if (cube && !InitCube(aiv, shape_.batch * jobs))
            return false;
        if (cube && shape_.halfSpectrum && outer_ == 1 && shape_.batch * jobs > 2 * blocks_) {
            // A single Stockham stage swaps the source and packet. Its
            // second slot must therefore hold the whole packed panel.
            const int next = fold_ ? 4 * cube_.lanes * cube_.width : PrefetchFloats(cube_, n_);
            if (next > OpParam::MIXED_ARENA_FLOATS - arena)
                return false;
            prefetch_ = next != 0;
            arena += next;
        }
        const int extra = !cube && (finish || full || horizontal) ? PairTableFloats(r_) : 0;
        const int matrix = (length * 2 + 7) / 8 * 8;
        std::vector<float> tw(matrix + extra);
        for (int i = 0; i < length; ++i) {
            const double angle = (inverse_ ? 1.0 : -1.0) * 6.28318530717958647692 * i / length;
            tw[i * 2] = static_cast<float>(std::cos(angle));
            tw[i * 2 + 1] = static_cast<float>(std::sin(angle));
        }
        if (cube)
            ColumnWeights(tw, n_, cube_);
        if (extra) {
            const int half = r_ / 2;
            for (int q = 0; q <= half; ++q) {
                for (int j = 1; j <= half; ++j) {
                    const int dst = matrix + 2 * (q * half + j - 1);
                    const int src = 2 * ((q * j) % r_) * m;
                    tw[dst] = tw[src];
                    tw[dst + 1] = tw[src + 1];
                }
            }
        }
        const size_t bytes = tw.size() * sizeof(float);
        rootBytes_ = static_cast<int>(bytes);
        if (MkiRtMemMallocDevice(&tw_, bytes, MKIRT_MEM_DEFAULT) != MKIRT_SUCCESS ||
            MkiRtMemCopy(tw_, bytes, tw.data(), bytes, MKIRT_MEMCOPY_HOST_TO_DEVICE) != MKIRT_SUCCESS)
            return false;
        if (std::getenv("ASDSIP_FFT_PLAN_TRACE"))
            std::cerr << "FFT2D_FUSION mode=" << int(mode_) << " n=" << n_ << " m=" << m << " r=" << r_
                      << " inverse=" << inverse_ << " tile=" << tile_ << " blocks=" << blocks_ << " ub=" << (arena * 4)
                      << " fold=" << fold_ << " prefetch=" << prefetch_ << " h=" << shape_.h << " w=" << shape_.w
                      << " batch=" << shape_.batch << '\n';
        return true;
    }

    size_t EstimateWorkspaceSize() override
    {
        return mode_ == Mode::RowTranspose ? 2 * sizeof(float) * n_ * n_ * shape_.batch : 0;
    }

    void Run(Tensor& input, Tensor& output, void* stream, workspace::Workspace& work) override
    {
        Run(input.data, output.data, stream, work);
    }

    void Run(void* x, void* y, void* stream, workspace::Workspace& workspace) override
    {
        auto* input = static_cast<float*>(x);
        auto* output = static_cast<float*>(y);
        auto* roots = static_cast<float*>(tw_);
        const int m = n_ / r_;
        if (mode_ == Mode::RowTranspose) {
            auto* scratch = static_cast<float*>(workspace.allocate(EstimateWorkspaceSize()));
            launch_fft2d_rows(blocks_, stream, input, output, roots, scratch, n_, shape_.batch);
            workspace.recycleLast();
        } else if (mode_ == Mode::RowGrouped || mode_ == Mode::RowPrefetch)
            launch_fft2d_horizontal(blocks_, stream, input, output, roots, m, r_, inverse_,
                                    mode_ == Mode::RowPrefetch ? tile_ : 0, rootBytes_, shape_.h, columnR_,
                                    shape_.batch);
        else if (mode_ == Mode::CubeFinish)
            launch_fft2d_cube(blocks_, stream, input, output, roots, params_, m, shape_.w, cube_.lanes, cube_.width,
                              outer_, prefetch_, fold_);
        else if (mode_ == Mode::Finish)
            launch_fft2d_finish(blocks_, stream, input, output, roots, m, r_, tile_, rootBytes_, shape_.w,
                                shape_.batch);
        else if (mode_ == Mode::Columns)
            launch_fft2d_full_columns(blocks_, stream, input, output, roots, r_, rootBytes_, shape_.w, shape_.batch);
        else
            launch_fft2d_columns(blocks_, stream, input, output, roots, m, r_, mode_ == Mode::Grouped, inverse_, tile_,
                                 shape_.w, shape_.batch, CubeInner(m / (m & -m)));
    }

private:
    bool InitCube(int aiv, int jobs)
    {
        using namespace Mki;
        const int aic = PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_CUBE);
        blocks_ = std::min({aiv / 2, aic, (jobs + 1) / 2});
        const int t = cube_.width, panels = cube_.kBlocks;
        const int lanes = cube_.lanes;
        if (t < 16 || t > 64 || t % 16 || (lanes != 16 && lanes != 32 && lanes != 64 && lanes != 128))
            return false;
        if ((lanes == 16 && t < 48) || (lanes == 128 && t > 32))
            return false;
        const int inputBytes = 64 * cube_.lanes * panels * t;
        const int weightBytes = 8 * panels * panels * t * t;
        const int l1 = panels == 1 ? 128 * 1024 + 4 * t * t : inputBytes + weightBytes;
        if (!blocks_ || uint64_t(l1) > PlatformInfo::Instance().GetL1Size())
            return false;
        OpParam::MixedCommonTiling params{};
        // Model each stripe as one row with prefix length one on the Cube side.
        params.n = params.tail = r_;
        params.rows = jobs;
        params.rowGroup = params.rowsPerAivTile = 1;
        params.kBlocks = params.outBlocks = panels;
        void* raw = nullptr;
        if (MkiRtMemMallocDevice(&raw, sizeof(params), MKIRT_MEM_DEFAULT) != MKIRT_SUCCESS)
            return false;
        params_ = static_cast<OpParam::MixedCommonTiling*>(raw);
        return MkiRtMemCopy(params_, sizeof(params), &params, sizeof(params), MKIRT_MEMCOPY_HOST_TO_DEVICE) ==
               MKIRT_SUCCESS;
    }

    Mode mode_;
    Matrix shape_;
    int columnR_;
    int n_, r_, blocks_ = 0, tile_ = 0, rootBytes_ = 0;
    OpParam::CubeTailPlan cube_;
    int outer_;
    OpParam::MixedCommonTiling* params_ = nullptr;
    bool fold_;
    bool inverse_;
    bool prefetch_ = false;
    void* tw_ = nullptr;
};

inline std::unique_ptr<FftOperation> MakeStripe(Mode mode, const StripePlan& plan, bool inverse)
{
    auto op = std::make_unique<StripeOp>(mode, plan, inverse);
    if (!op->init())
        throw std::runtime_error("Cannot initialize experimental C2C 2D stripe");
    return op;
}
} // namespace AsdSip::fft2d
