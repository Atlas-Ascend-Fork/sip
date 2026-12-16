# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify long 1D C2C using the standalone fft_bench and its linked SIP libraries."""

import argparse
import csv
import ctypes as ct
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


# (length, external batch, expected top-level route, factor, inner length)
CASES = (
    (9024, 3, "split", 2, 4512),
    (16352, 1, "split", 2, 8176),
    (9003, 3, "split", 3, 3001),
    (9001, 3, "bluestein", 0, 32768),
    (18002, 1, "split", 2, 9001),
    (524309, 1, "bluestein", 0, 2097152),
    (9009, 3, "split", 3, 3003),
    (259616, 1, "split", 32, 8113),
    (272160, 1, "split", 32, 8505),
    (2097152, 1, "split", 1024, 2048),
    (12400927, 1, "split", 7, 1771561),
    (16384, 1, "RegBase", 0, 0),
)


def needs_fallback(n):
    for p in (2, 3, 5, 7, 11, 13, 17, 19):
        while n % p == 0:
            n //= p
    return n != 1


def bind(lib, name, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, ct.c_int
    return fn


def check(status):
    if status:
        raise RuntimeError(f"SIP/ACL status {status}")


def plan_grid(device, out):
    # Public make-plan and workspace query for precisely the former 32-multiple holes.
    acl = ct.CDLL("libascendcl.so", mode=ct.RTLD_GLOBAL)
    sip = ct.CDLL("libasdsip.so")
    ptr = ct.c_void_p
    create = bind(sip, "asdFftCreate", ct.POINTER(ptr))
    make = bind(
        sip,
        "asdFftMakePlan1D",
        ptr,
        ct.c_int64,
        ct.c_int,
        ct.c_int,
        ct.c_int64,
        ct.c_int,
    )
    query = bind(sip, "asdFftGetWorkspaceSize", ptr, ct.POINTER(ct.c_size_t))
    destroy = bind(sip, "asdFftDestroy", ptr)
    check(bind(acl, "aclInit", ct.c_char_p)(None))
    failures = 0
    try:
        check(bind(acl, "aclrtSetDevice", ct.c_int)(device))
        with (out / "plans.csv").open("w", newline="") as table:
            writer = csv.writer(table)
            writer.writerow(("n", "batch", "direction", "workspace_bytes", "status"))
            for n in range(9024, 16385, 32):
                if not needs_fallback(n):
                    continue
                for inverse, direction in enumerate(("forward", "inverse")):
                    handle, size = ptr(), ct.c_size_t()
                    check(create(ct.byref(handle)))
                    try:
                        status = make(handle, n, 0x10, 0x10 + inverse, 16, 0x10)
                        if not status:
                            status = query(handle, ct.byref(size))
                    finally:
                        check(destroy(handle))
                    ok = status == 0 and size.value > 0
                    writer.writerow(
                        (
                            n,
                            16,
                            direction,
                            size.value,
                            "ok" if ok else f"failed {status}",
                        )
                    )
                    failures += not ok
    finally:
        check(bind(acl, "aclFinalize")())
    return failures


def check_execution(bench, device, case, tmp, log, writer):
    n, batch, route, factor, inner = case
    if os.environ.get("ASDSIP_FFT_C2C_DECOMPOSE") == "1":
        if n == 16384:
            route, factor, inner = "split", 128, 128
    rng = np.random.default_rng(n)
    x = (rng.standard_normal((batch, n)) + 1j * rng.standard_normal((batch, n))).astype(
        np.complex64
    )
    if batch > 1:
        x[0] = 0
        x[0, -1] = 1 + 2j
    source = tmp / "input.bin"
    dest = tmp / "output.bin"
    timings = tmp / "time.csv"
    x.tofile(source)
    failures = 0
    for inv, direction in enumerate(("forward", "inverse")):
        alias = int(inv and batch > 1)
        samples = 2 if alias else 1
        dest.unlink(missing_ok=True)
        args = [
            bench,
            1,
            "c2c",
            n,
            batch,
            source,
            dest,
            timings,
            samples,
            0,
            direction,
            n,
            device,
            alias,
        ]
        run = subprocess.run(
            list(map(str, args)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log.write(f"\nN={n} B={batch} {direction}\n{run.stdout}")
        log.flush()
        if route in ("split", "bluestein"):
            pattern = rf"ASDSIP_DECOMPOSE_FFT N={n} batch={batch} forward={1 - inv} factor={factor} inner={inner}\b"
        else:
            pattern = rf"A5_FFT_BACKEND backend={route} N={n} effective_batch={batch} forward={1 - inv}\b"
        ok = (
            run.returncode == 0
            and re.search(pattern, run.stdout) is not None
            and "input_unchanged=1" in run.stdout
        )
        ok = ok and "SIMT-C2C" not in run.stdout and "DFT-C2C" not in run.stdout
        if n == 259616:
            ok = (
                ok
                and f"ASDSIP_MIXED_FFT N=8113 batch=32 pass=0 inverse={inv} cube_tail=1 tail=61"
                in run.stdout
            )
        if n == 12400927:
            ok = ok and "ASDSIP_DECOMPOSE_FFT N=1771561 batch=7" in run.stdout
        if n == 18002:
            ok = (
                ok
                and f"ASDSIP_DECOMPOSE_FFT N=9001 batch=2 forward={1 - inv} factor=0"
                in run.stdout
            )
        if n == 524309:
            ok = (
                ok
                and "ASDSIP_DECOMPOSE_FFT N=2097152 batch=1 forward=1 factor=1024 inner=2048"
                in run.stdout
            )
        if n == 9024:
            ok = (
                ok
                and f"ASDSIP_MIXED_FFT N=4512 batch=6 pass=0 inverse={inv} cube_tail=1 tail=47"
                in run.stdout
            )
        error = None
        if ok:
            values = np.fromfile(dest, np.complex64)
            ok = values.size == x.size
            if ok:
                signal = x.astype(np.complex128)
                reference = np.fft.ifft(signal) * n if inv else np.fft.fft(signal)
                diff = np.linalg.norm(values.reshape(batch, n) - reference, axis=1)
                error = float(np.max(diff / np.linalg.norm(reference, axis=1)))
                ok = np.isfinite(error) and error <= 1e-3
        size = re.search(r"^RESULT .*?workspace_bytes=(\d+)", run.stdout, re.MULTILINE)
        ok = ok and size is not None
        if ok and route in ("split", "bluestein"):
            ok = re.search(pattern + rf" workspace={size[1]}\b", run.stdout) is not None
        writer.writerow(
            (
                n,
                batch,
                direction,
                device,
                alias,
                samples,
                route,
                factor,
                inner,
                size[1] if size else "",
                error,
                "ok" if ok else "failed",
            )
        )
        failures += not ok
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("device", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--grid",
        action="store_true",
        help="also check make-plan on every target multiple of 32",
    )
    parser.add_argument(
        "--lengths", type=int, nargs="+", choices=[case[0] for case in CASES]
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["SIP_FFT_BACKEND"] = "internal"
    os.environ["ASDSIP_FFT_PLAN_TRACE"] = "1"
    failures = 0
    with (
        tempfile.TemporaryDirectory() as tmp,
        (args.output / "device.log").open("w") as log,
        (args.output / "device.csv").open("w", newline="") as table,
    ):
        writer = csv.writer(table)
        writer.writerow(
            (
                "n",
                "batch",
                "direction",
                "device",
                "alias",
                "executions",
                "route",
                "factor",
                "inner",
                "workspace_bytes",
                "max_row_rel_l2",
                "status",
            )
        )
        for case in CASES:
            if not args.lengths or case[0] in args.lengths:
                failures += check_execution(
                    args.bench.resolve(), args.device, case, Path(tmp), log, writer
                )
                table.flush()
    if args.grid:
        failures += plan_grid(args.device, args.output)
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
