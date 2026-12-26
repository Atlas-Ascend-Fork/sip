# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run one public multidimensional FFT per case and check its axis routes and FP64 output."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


def cases(group):
    # Public real lengths, operation, sign, batch, and axes expected to reuse a standalone plan.
    if group == "c2c":
        yield (32, 64), "c2c", "forward", 2, ()
        # Multi-pass SIMD, with an odd column tail, paired vectors and full columns.
        yield (1952, 95), "c2c", "forward", 1, ()
        yield (32, 3904), "c2c", "inverse", 2, ()
        yield (608, 512), "c2c", "forward", 1, ()
        yield (97, 127), "c2c", "forward", 3, ()
        yield (589, 96), "c2c", "inverse", 2, ()
        yield (96, 96), "c2c", "inverse", 3, ()
        yield (3, 9009), "c2c", "forward", 2, (0, 1)
        yield (9009, 3), "c2c", "inverse", 2, (0, 1)
        yield (2, 3, 9009), "c2c", "forward", 1, (0, 1, 2)
        yield (3, 9001), "c2c", "inverse", 1, (0, 1)
    elif group == "real2d":
        # Compact half spectra must never select a complex row transform.
        for op, sign in (("r2c", "forward"), ("c2r", "inverse")):
            for shape, batch in (
                ((1, 499), 2),
                ((96, 191), 2),  # H equals the half-spectrum width.
                ((97, 127), 3),
                ((589, 95), 3),
                ((608, 1023), 2),
                ((32, 3904), 2),
                (
                    (134, 129),
                    3,
                ),  # Two frequencies, one-column tail, odd number of jobs.
                ((356, 2048), 1),  # Four frequencies, 65 jobs on 64 AIVs.
                ((824, 1025), 2),  # Eight frequencies, multiple waves across batches.
                ((67, 8192), 1),  # 65 stripes, including an unpaired one-column tail.
                ((129, 2053), 1),  # Long convolution, one row after a full alias group.
                ((258, 4106), 1),  # Even packing and more than two alias groups.
                ((257, 6158), 1),  # Prime column and long real row.
                ((674, 384), 1),  # Complex column must not be folded in half.
                ((771, 1052), 1),  # Composite lengths on both axes.
                ((277, 1662), 2),  # Same large prime in the column and packed row.
                ((3296, 257), 2),  # Alternate UB slots across batches.
                ((3424, 257), 2),  # A second input stripe exceeds the UB limit.
            ):
                yield shape, op, sign, batch, ()
    elif group == "dts-complex":
        yield (639, 639, 639), "c2c", "forward", 1, (0, 1, 2)
        yield (511, 511, 256), "c2c", "inverse", 1, (0, 1, 2)
    elif group == "dts-real":
        yield (
            (255, 1023, 1020),
            "c2r",
            "forward",
            1,
            (0, 1, 2),
        )  # hfftn input ends in 511 bins
        yield (1023, 1023, 127), "r2c", "inverse", 1, (0, 1, 2)
        yield (499, 499, 499), "r2c", "forward", 1, (0, 1, 2)
    elif group == "dts-irfft2":
        yield (
            (16383, 32764),
            "c2r",
            "inverse",
            1,
            (0, 1),
        )  # input half spectrum is 16383 x 16383
    else:
        yield (32, 64), "c2c", "forward", 2, ()
        yield (5, 7, 16), "r2c", "forward", 2, (0, 1, 2)
        yield (3, 5, 1020), "c2r", "forward", 2, (0, 1, 2)
        yield (1, 499), "c2c", "inverse", 2, ()
        yield (257, 499), "c2c", "forward", 2, (0, 1)
        yield (257, 11, 263), "c2c", "inverse", 2, (0, 1, 2)
        yield (63, 63, 511), "c2c", "forward", 1, (0, 1, 2)
        yield (3, 7, 1025), "r2c", "forward", 3, (0, 1, 2)
        for shape in ((3, 9001), (3, 9009), (2, 3, 18002)):
            for op in ("r2c", "c2r"):
                for sign in ("forward", "inverse"):
                    # The 2D length-3 axis already has a dedicated Mixed plan.
                    axes = (1,) if len(shape) == 2 else (0, 1, 2)
                    yield shape, op, sign, 2, axes


def tensor_shapes(shape, op, batch):
    full = (batch, *shape)
    half = (*full[:-1], shape[-1] // 2 + 1)
    return (half if op == "c2r" else full), (half if op == "r2c" else full)


def dense_input(path, shape, op, sign, batch):
    rng = np.random.default_rng(271)
    x = rng.standard_normal((batch, *shape))
    axes = tuple(range(1, len(shape) + 1))
    if op == "c2c":
        x = (x + 1j * rng.standard_normal(x.shape)).astype(np.complex64)
        spectrum = x.astype(np.complex128)
        ref = (
            np.fft.fftn(spectrum, axes=axes)
            if sign == "forward"
            else np.fft.ifftn(spectrum, axes=axes) * math.prod(shape)
        )
    elif op == "r2c":
        x = x.astype(np.float32)
        ref = np.fft.rfftn(x.astype(np.float64), axes=axes)
        if sign == "inverse":
            ref = ref.conj()
    else:
        x = np.fft.rfftn(x, axes=axes).astype(np.complex64)
        spectrum = x.astype(np.complex128)
        ref = np.fft.irfftn(
            spectrum if sign == "inverse" else spectrum.conj(), s=shape, axes=axes
        ) * math.prod(shape)
    x.tofile(path)
    return ref


def sparse_input(path, shape, op, batch):
    inp, _ = tensor_shapes(shape, op, batch)
    x = np.memmap(
        path, dtype=np.float32 if op == "r2c" else np.complex64, mode="w+", shape=inp
    )
    point = tuple(min(i + 2, n - 1) for i, n in enumerate(inp[1:]))
    amplitude = 0.75 if op == "r2c" else 0.75 - 0.5j
    x[(slice(None),) + (0,) * len(shape)] = 0.5
    x[(slice(None),) + point] = amplitude
    x.flush()
    return point, amplitude


def sparse_error(output, shape, op, sign, point, amplitude):
    # One non-DC impulse/bin exercises the phase and permutation of every axis. Check all output elements.
    phases = [
        np.exp((2j if sign == "inverse" else -2j) * np.pi * k * np.arange(m) / n)
        for k, n, m in zip(point, shape, output.shape[1:])
    ]
    rows = output.reshape(-1, output.shape[-1])
    block = max(1, (1 << 18) // rows.shape[1])
    error = energy = 0.0
    for start in range(0, len(rows), block):
        end = min(start + block, len(rows))
        indexes = np.unravel_index(np.arange(start, end), output.shape[:-1])
        wave = np.full(end - start, amplitude, dtype=np.complex128)
        for axis, index in enumerate(indexes[1:]):
            wave *= phases[axis][index]
        ref = wave[:, None] * phases[-1]
        ref = 0.5 + (2 * ref.real if op == "c2r" else ref)
        error += np.sum(np.abs(rows[start:end] - ref) ** 2)
        energy += np.sum(np.abs(ref) ** 2)
    return math.sqrt(error / energy)


def run(bench, device, folder, shape, op, sign, batch, expected, log, alias=False):
    inp, out = folder / "input.bin", folder / "output.bin"
    _, outshape = tensor_shapes(shape, op, batch)
    large = math.prod(shape) > 1 << 22
    if large:
        point, amplitude = sparse_input(inp, shape, op, batch)
    else:
        ref = dense_input(inp, shape, op, sign, batch)
    args = [
        bench,
        len(shape),
        op,
        shape[0],
        batch,
        inp,
        out,
        folder / "events.csv",
        0,
        0,
        sign,
        shape[1],
        device,
        int(alias),
    ]
    if len(shape) == 3:
        args.append(shape[2])
    proc = subprocess.run(
        list(map(str, args)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log.write(f"{shape} {op} {sign} B{batch}\n{proc.stdout}\n")
    log.flush()
    proc.check_returncode()
    if op == "c2c" and ("SIMT-C2C" in proc.stdout or "DFT-C2C" in proc.stdout):
        raise ValueError("unexpected legacy C2C route")
    if (
        op == "c2c"
        and len(shape) == 2
        and "ASDSIP_FFT2D_STRIPES_DISABLED" in proc.stdout
    ):
        expected = (0, 1)
    elif op == "c2c" and len(shape) == 2 and not expected:
        marker = "FFT2D_AXIS_ONLY" if 1 in shape else "FFT2D_FUSION"
        if marker not in proc.stdout:
            raise ValueError(f"missing 2D C2C route {marker}")
    elif op in ("r2c", "c2r") and len(shape) == 2 and not expected:
        if shape[0] == 1:
            if "FFT2D_AXIS_ONLY" not in proc.stdout:
                raise ValueError("missing single real row transform")
        elif shape in ((257, 6158), (674, 384), (771, 1052), (277, 1662)):
            hits = re.findall(
                r"FFT2D_CHIRP n=(\d+) .*?rows=(\d+) .*?complex=(\d+)", proc.stdout
            )
            h, w = shape
            axes = [(h, batch * (w // 2 + 1), 1)]
            if shape != (674, 384):
                axes.append((w, batch * h, 0))
            else:
                expected = (1,)
            if sorted(tuple(map(int, hit)) for hit in hits) != sorted(axes):
                raise ValueError(f"unexpected convolution axes {hits}, expected {axes}")
        else:
            if shape in ((129, 2053), (258, 4106)):
                if f"FFT2D_CHIRP n={shape[1]} length=8192" not in proc.stdout:
                    raise ValueError("missing long real row fusion")
            widths = re.findall(r"FFT2D_FUSION .*? w=(\d+)", proc.stdout)
            if not widths or any(int(w) != shape[1] // 2 + 1 for w in widths):
                raise ValueError(f"unexpected half-spectrum widths {widths}")
    grid = shape if op == "c2c" else (*shape[:-1], shape[-1] // 2 + 1)
    axis_rows = [
        (axis, shape[axis], batch * math.prod(grid[:axis] + grid[axis + 1 :]))
        for axis in expected
    ]
    observed = re.findall(
        r"ASDSIP_1D_AXIS_FALLBACK dim=(\d+) N=(\d+) rows=(\d+)", proc.stdout
    )
    if sorted(tuple(map(int, item)) for item in observed) != sorted(axis_rows):
        raise ValueError(f"axis routes {observed}, expected {axis_rows}")
    output = np.memmap(
        out, dtype=np.float32 if op == "c2r" else np.complex64, mode="r", shape=outshape
    )
    if out.stat().st_size != output.nbytes:
        raise ValueError("unexpected output length")
    if large:
        err = sparse_error(output, shape, op, sign, point, amplitude)
    else:
        # Propagate NaN from any batch to the caller's finite-error check.
        errors = []
        for y, r in zip(output, ref):
            errors.append(np.linalg.norm(y - r) / np.linalg.norm(r))
        err = np.max(errors)
    return err, ",".join(map(str, sorted(expected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("device", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--group",
        choices=("axes", "c2c", "real2d", "dts-complex", "dts-real", "dts-irfft2"),
        default="axes",
    )
    args = parser.parse_args()
    os.environ["SIP_FFT_BACKEND"] = "internal"
    os.environ["ASDSIP_FFT_PLAN_TRACE"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    failed = False
    with (
        (args.output / "results.csv").open("w", newline="") as table,
        (args.output / "device.log").open("w") as log,
    ):
        writer = csv.writer(table)
        writer.writerow(
            (
                "shape",
                "op",
                "direction",
                "batch",
                "device",
                "fallback_axes",
                "rel_l2",
                "status",
            )
        )
        for shape, op, sign, batch, expected in cases(args.group):
            routes, err, status = "", None, "ok"
            try:
                with tempfile.TemporaryDirectory(dir=args.output) as temporary:
                    err, routes = run(
                        args.bench.resolve(),
                        args.device,
                        Path(temporary),
                        shape,
                        op,
                        sign,
                        batch,
                        expected,
                        log,
                        alias=args.group == "real2d",
                    )
                if not np.isfinite(err) or err > (
                    1e-3 if max(shape) <= 16384 else 1e-2
                ):
                    status = "accuracy failure"
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                status = str(exc)
            failed |= status != "ok"
            writer.writerow(
                (
                    "x".join(map(str, shape)),
                    op,
                    sign,
                    batch,
                    args.device,
                    routes,
                    err,
                    status,
                )
            )
            table.flush()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
