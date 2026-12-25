# Ascend950 mixed FFT validation

The common core serves contiguous FP32/complex64 1D transforms and eligible 1D passes
of multidimensional transforms. Standalone mixed C2C supports all non-power-of-two
lengths for which the full roots and two padded rows fit in the 212 KiB UB (currently up to 9000).
Standalone forward R2C and inverse C2R use Mixed for lengths 1 through 8192,
except powers of two from 32 onward which use RegBase. All three require a positive row count. C2C requires
`2 * length * rows <= INT32_MAX`. R2C and C2R require `spectrumFloats * rows <= INT32_MAX`,
where `spectrumFloats` per row is `length + 1` for odd lengths and `length + 2` for even lengths.
On the Ascend 950 native backend, 2D and 3D plans reuse the standalone 1D planner
for contiguous axes that their existing paths cannot handle. Each pass uses its
actual row count, type and direction. Run
`python3 test_nd_axes.py <fft_bench> <device> <output>` to check axis selection and accuracy.
On Ascend 950 with CANN 9.3 or later, eligible native 2D C2C matrices use fused
row and column stages. A singleton axis can be skipped. With two nontrivial axes,
a contiguous C2C row or transposed column of length N up to 8192 can use Bluestein
when its largest prime factor P exceeds 251. For convolution length L above 8192,
the planner first checks `N * P * slots >= 208 * L * rows`. Here `slots` rounds the
axis row count up to a whole wave of AIVs. This empirical estimate includes
idle AIVs in the final wave of the direct large-radix transform.
If the check fails, only a single wave of rows (at most 64 on a 64-AIV device)
with `N * P >= 192 * L` is reconsidered. The direct paired-frequency loop
has `floor(P / 4) * (N / P)` tasks. Round this count up to a multiple of 256
threads and substitute four times the rounded count for N in the first check.
The row count includes the external batch within the current matrix group.
Other axes reuse 1D plans. Earlier toolchains use 1D plans with transposes.
In both cases the plan groups
complete matrices before deriving row counts, with 64-bit input and output offsets.
The 32-bit indexing limit applies within each group, including padded row strides.
If splitting cannot keep the next matrix group 32-byte aligned within this
limit, plan creation fails. An individually aligned matrix larger than 2 GiB
can run alone subject to its axis index checks.
The public batch remains a positive int32. The input, output and largest group's
workspace must fit in device memory. Use `--group c2c` for the dedicated 2D cases.

On Ascend 950 builds with CANN 9.3 or later, forward R2C and inverse C2R
can use column kernels directly on the compact H x (W/2+1) complex spectrum
(integer division). The real 1D row pass runs first for R2C and last for C2R.
The fused plan requires H in 1..8192, W in 2..8192, signed 32-bit indexing
of the interleaved half spectrum, and a supported column layout. When column
fusion is unavailable, transposes keep the two transforms contiguous. Each
eligible axis can independently use Bluestein for a large prime factor.
Only the real axis folds even lengths in half. The complex column uses the
full height. Convolutions up to 8192 points run in local memory, while longer
ones use grouped stages when the estimated butterfly work justifies them.
Use `--group real2d` on these builds to check in-place execution, half-spectrum
strides and independent axis selection.

Exact aliasing on the common core uses a temporary output and copy-back.
Partially overlapping buffers are rejected.

Long contiguous 1D C2C lengths rejected by the native factorization use recursive
Cooley–Tukey decomposition or Bluestein convolution. With the CANN environment
and the candidate SIP libraries loaded, run the public-API regression with
`python3 test_long_c2c.py <fft_bench> <device> <output> --grid`. The grid checks
plan creation and workspace for both directions of the former 32-multiple gaps
between 9001 and 16384. Representative executions compare against NumPy in FP64.
Set `ASDSIP_FFT_C2C_DECOMPOSE=1` before creating a plan to select decomposition
for any native contiguous 1D C2C length from 9001 through 134217728 in either
direction. This also admits lengths otherwise served by Arch35 or a power-of-two
kernel. The host-only `test_plan --long-decomposition` checks the split or
convolution dimensions for every length in this interval.

For contiguous forward R2C and inverse C2R, the long fallback uses one complex
FFT of length `N/2` for even N or `N` for odd N. Above 8192, powers of two through
131072 keep RegBase by default. Other lengths use decomposition. Both directions
process groups of rows together. In-place R2C processes groups from the end to
avoid overwriting unread input. If the top-level complex transform needs
Bluestein, the first and last stages also handle the real transform boundaries.
Set `ASDSIP_FFT_REAL_DECOMPOSE=1` before creating a plan to select the candidate
for any length from 8193 through 134217728. The same host check validates both
real boundary stages for every long length. With the candidate libraries loaded,
`python3 test_long_real.py <fft_bench> <device> <output>` checks public execution
and accuracy without timing. Use `--group large-output` to check for overflow
when reconstructing an even half spectrum. Use `--group upper` for the upper endpoints or
`--group convolutions` for each power-of-two convolution size. Use
`--grid FIRST LAST` to make and execute both default plans for each length
in an inclusive interval, reusing the ACL context and checking FP64 references.

The factor plan uses a binary prefix followed by ascending odd factors, reusing
the same stage for repeated factors. Radix 3, 5 and 7 use SIMD butterflies; larger
odd factors use a shared symmetric stage with single or paired outputs. Paired
outputs are selected for lengths of at least 1824. There is no per-prime top-level
implementation or experimental configuration switch.

All common mixed passes, including those reused by square 2D plans, use
UB-sized multirow tiles. Complex lengths up
to 2944 use four data regions; 2976 through 6720 use three rotating regions (one row above 3808).
Larger supported mixed lengths use two dynamically sized data regions; a tile
completes its output before reusing these regions.
Real transforms use a compact N+128-float row stride, with three regions for
5344 through 6688 and four elsewhere. The fixed-capacity row kernels and the old/new scheduler flag are removed.
The public transpose is unchanged. See the [integration report](../fft1d_optimized/MULTIROW_REPORT.md)
for the bounded validation suite and measured coverage.

After sourcing CANN and building/installing SIP, build the tests with:

```bash
bash tests/standalone/fft_mixed/build.sh <source> <install> <bin>
python3 tests/standalone/fft_mixed/run.py --candidate <install> \
    --binary <bin>/fft_bench --device <device> --output <new-results> --smoke
```

The build runs 741 capacity-layout checks, 768 factor-plan/selection checks and
11 negative selection checks, and
compiles the existing `fft1d_optimized/bench.cpp` public tensor-API benchmark.
Python validation reuses its FP64 golden generator and device snapshot helpers;
NumPy is required. Use `--alias` for exact in-place validation. Every execution
checks the input, output size/finiteness, FP64 relative L2 (limit 1e-3), complete
ACL Event samples and the candidate's actual core selection.

`cases.json` contains 30 configurations: 15 lengths, 18 C2C forward/inverse and
12 real transforms, with row batches 1, 7, 64 and representative 2D axis counts.
They cover single, repeated and combined odd factors. Upstream 889eafc was
verified to use C2C arch35 or real Stockham for these cases; small real DFT and
unsupported high-prime cases are excluded from the performance comparison.

For performance comparison, additionally pass `--baseline <baseline-install>`
and omit `--smoke`. The runner measures both separately installed libraries in
two reversed-order rounds, with 300 complete Event samples per version and case.
Use a baseline that supports all cases, record its exact revision, and inspect
the saved device snapshots. There is no automatic migration, remote build,
profiler, or queue management. A new output directory is required for each run;
failures and generated evidence are retained outside the source tree.

Validation before repository cleanup used computation revision 2e10b03 against
the original 889eafc route: all 30 configurations were faster in both rounds,
with geometric mean speedup 2.325x and maximum relative L2 4.704e-7. Of the 120
formal requests, 24 started on a shared device, so this is not an exclusive-device
performance guarantee. Separate structured, alias, high-prime and 2D reuse
checks passed. These are historical measurements of that frozen build, not a
new timing claim for the cleaned submission. Detailed experiment archives are
kept outside this repository's proposed changes.

The square-2D replacement suite is available through
`../fft1d_optimized/run.py --mixed-2d` with the same baseline/candidate, binary,
device and output arguments: four formal comparisons and three functional cases.
