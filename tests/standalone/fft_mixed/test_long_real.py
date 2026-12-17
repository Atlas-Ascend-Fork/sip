# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check public real FFT plans and outputs on one device, with no timed launches."""

import argparse
from contextlib import ExitStack
import csv
import ctypes as ct
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


def first_prime(n):
    while any(n % p == 0 for p in range(2, math.isqrt(n) + 1)):
        n += 1
    return n


def cases(group):
    # Length, rows, force decomposition, expected real decomposition, exact alias.
    if group == "large-output":
        # Whole Vec, split Cube, whole Cube and the grouped real boundary.
        for n, rows in ((1536, 1), (3894, 1), (5618, 16), (5618, 256), (10000, 1)):
            yield n, rows, False, n > 8192, False
    elif group == "upper":
        for n in ((1 << 27) - 39, (1 << 27) - 1, 1 << 27):
            yield n, 1, n == 1 << 27, True, False
        yield 1 << 27, 1, False, True, False
    elif group == "convolutions":
        for exponent in range(15, 29):
            p = first_prime(max(9001, (1 << (exponent - 2)) + 1))
            yield p, 1, True, True, False
    else:
        for n in (1, 8192, 16384, 131072):
            yield n, 1, False, False, False
        for n in (8193, 8194, 8195, 8196, 8224, 9009, 17496, 262144):
            yield n, 1, False, True, False
        yield 8832, 3, False, True, True
        yield 9001, 3, True, True, True
        # Exercise main and tail groups with a shared workspace and exact aliasing.
        yield 9001, 33, False, True, True
        # The R2C output grows by one float per row. Exercise the default
        # reverse group traversal across a partial group with exact aliasing.
        yield 9009, 117, False, True, True
        yield 18002, 33, False, True, True
        yield 9003, 2, True, True, False
        yield 18002, 2, True, True, False
        yield 65537, 1, False, True, False
        yield 131074, 1, False, True, False


def input_data(n, rows, forward):
    h = n // 2 + 1
    if n >= 1 << 20:
        x = np.zeros(n if forward else h, dtype=np.float32 if forward else np.complex64)
        x[0] = 0.5
        if forward:
            x[-1] = 1
        else:
            x[(n - 1) // 2] = 1 + 0.5j
            if n % 2 == 0:
                x[-1] = 0.25
        return x, None
    rng = np.random.default_rng(2 * n + forward)
    if forward:
        x = rng.standard_normal((rows, n)).astype(np.float32)
        return x, np.fft.rfft(x.astype(np.float64))
    x = (rng.standard_normal((rows, h)) + 1j * rng.standard_normal((rows, h))).astype(
        np.complex64
    )
    x[:, 0] = x[:, 0].real
    if n % 2 == 0:
        x[:, -1] = x[:, -1].real
    return x, np.fft.irfft(x.astype(np.complex128), n=n) * n


def relative_error(path, n, rows, forward, ref):
    count = n // 2 + 1 if forward else n
    dtype = np.complex64 if forward else np.float32
    if path.stat().st_size != rows * count * np.dtype(dtype).itemsize:
        raise ValueError("unexpected output byte count")
    output = np.memmap(path, dtype=dtype, mode="r", shape=(rows, count))
    return array_error(output, n, forward, ref)


def array_error(output, n, forward, ref):
    if ref is not None:
        return float(
            np.max(np.linalg.norm(output - ref, axis=1) / np.linalg.norm(ref, axis=1))
        )
    # Closed-form FP64 references for the largest lengths avoid a second full-size host FFT.
    error = energy = 0.0
    count = output.shape[1]
    for start in range(0, count, 1 << 19):
        j = np.arange(start, min(start + (1 << 19), count), dtype=np.int64)
        if forward:
            expected = 0.5 + np.exp((2j * np.pi / n) * j)
        else:
            phase = (2 * np.pi / n) * ((j * ((n - 1) // 2)) % n)
            expected = 0.5 + 2 * np.cos(phase) - np.sin(phase)
            if n % 2 == 0:
                expected += np.where(j % 2 == 0, 0.25, -0.25)
        delta = output[0, start : start + j.size] - expected
        error += float(np.vdot(delta, delta).real)
        energy += float(np.vdot(expected, expected).real)
    return math.sqrt(error / energy)


def public_grid(device, first, last, output):
    """Keep one ACL context while creating and executing a fresh public plan per case."""
    acl = ct.CDLL("libascendcl.so", mode=ct.RTLD_GLOBAL)
    meta = ct.CDLL("libnnopbase.so", mode=ct.RTLD_GLOBAL)
    sip = ct.CDLL("libasdsip.so")
    ptr, size, i64 = ct.c_void_p, ct.c_size_t, ct.c_int64

    def bind(lib, name, *args, returns=ct.c_int):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, returns
        return fn

    def check(rc, name):
        if rc:
            raise RuntimeError(f"{name} status={rc}")

    alloc = bind(acl, "aclrtMalloc", ct.POINTER(ptr), size, ct.c_int)
    free = bind(acl, "aclrtFree", ptr)
    copy = bind(acl, "aclrtMemcpy", ptr, size, ptr, size, ct.c_int)
    sync = bind(acl, "aclrtSynchronizeStream", ptr)
    tensor = bind(
        meta,
        "aclCreateTensor",
        ct.POINTER(i64),
        ct.c_uint64,
        ct.c_int,
        ct.POINTER(i64),
        i64,
        ct.c_int,
        ct.POINTER(i64),
        ct.c_uint64,
        ptr,
        returns=ptr,
    )
    release_tensor = bind(meta, "aclDestroyTensor", ptr)
    create = bind(sip, "asdFftCreate", ct.POINTER(ptr))
    destroy = bind(sip, "asdFftDestroy", ptr)
    set_stream = bind(sip, "asdFftSetStream", ptr, ptr)
    make = bind(sip, "asdFftMakePlan1D", ptr, i64, ct.c_int, ct.c_int, i64, ct.c_int)
    query = bind(sip, "asdFftGetWorkspaceSize", ptr, ct.POINTER(size))
    set_workspace = bind(sip, "asdFftSetWorkspace", ptr, ptr)
    execute = {
        fwd: bind(sip, "asdFftExec" + ("R2C" if fwd else "C2R"), ptr, ptr, ptr)
        for fwd in (True, False)
    }

    def device_buffer(stack, num_bytes):
        address = ptr()
        check(alloc(ct.byref(address), num_bytes, 0), "allocate")
        stack.callback(free, address)
        return address

    def descriptor(stack, length, dtype, address):
        dims, strides = (i64 * 2)(1, length), (i64 * 2)(length, 1)
        t = tensor(dims, 2, dtype, strides, 0, 2, dims, 2, address)
        if not t:
            raise RuntimeError("aclCreateTensor returned null")
        stack.callback(release_tensor, t)
        return t

    os.environ.update(
        SIP_FFT_BACKEND="internal",
        ASDSIP_FFT_REAL_DECOMPOSE="0",
        ASDSIP_FFT_PLAN_TRACE="0",
    )
    failures = 0
    with ExitStack() as runtime, (output / "grid.csv").open("w", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(("n", "op", "device", "workspace_bytes", "rel_l2", "status"))
        check(bind(acl, "aclInit", ct.c_char_p)(None), "aclInit")
        runtime.callback(bind(acl, "aclFinalize"))
        check(bind(acl, "aclrtSetDevice", ct.c_int)(device), "set device")
        stream = ptr()
        check(
            bind(acl, "aclrtCreateStream", ct.POINTER(ptr))(ct.byref(stream)),
            "create stream",
        )
        runtime.callback(bind(acl, "aclrtDestroyStream", ptr), stream)
        for n in range(first, last + 1):
            for fwd in (True, False):
                op, size_bytes, err, status = (
                    "r2c" if fwd else "c2r",
                    size(),
                    None,
                    "ok",
                )
                try:
                    with ExitStack() as stack:
                        x, ref = input_data(n, 1, fwd)
                        y = np.empty(
                            n // 2 + 1 if fwd else n,
                            dtype=np.complex64 if fwd else np.float32,
                        )
                        inp, out = (
                            device_buffer(stack, x.nbytes),
                            device_buffer(stack, y.nbytes),
                        )
                        check(copy(inp, x.nbytes, x.ctypes.data, x.nbytes, 1), "upload")
                        a = descriptor(stack, x.size, 0 if fwd else 16, inp)
                        b = descriptor(stack, y.size, 16 if fwd else 0, out)
                        handle = ptr()
                        check(create(ct.byref(handle)), "create")
                        stack.callback(destroy, handle)
                        check(set_stream(handle, stream), "set stream")
                        check(
                            make(
                                handle,
                                n,
                                0x12 if fwd else 0x11,
                                0x10 if fwd else 0x11,
                                1,
                                0x10,
                            ),
                            "make plan",
                        )
                        check(query(handle, ct.byref(size_bytes)), "query workspace")
                        if size_bytes.value:
                            scratch = device_buffer(stack, size_bytes.value)
                            check(set_workspace(handle, scratch), "set workspace")
                        check(execute[fwd](handle, a, b), "execute")
                        check(sync(stream), "synchronize")
                        check(
                            copy(y.ctypes.data, y.nbytes, out, y.nbytes, 2), "download"
                        )
                        err = array_error(y.reshape(1, -1), n, fwd, ref)
                        if not np.isfinite(err) or err > (1e-3 if n <= 16384 else 1e-2):
                            raise ValueError("accuracy")
                except (RuntimeError, ValueError) as exc:
                    status = str(exc)
                    failures += 1
                writer.writerow((n, op, device, size_bytes.value, err, status))
            if n == first or n % 128 == 0:
                table.flush()
    return int(failures != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("device", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--group",
        choices=("boundaries", "convolutions", "upper", "large-output"),
        default="boundaries",
    )
    parser.add_argument(
        "--grid",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        help="execute every length on the default route using a single ACL context",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.grid:
        if not 1 <= args.grid[0] <= args.grid[1] <= 1 << 27:
            parser.error("the public length range is 1 to 134217728")
        return public_grid(args.device, *args.grid, args.output)
    failures = 0
    with (
        tempfile.TemporaryDirectory(dir=args.output) as tmp,
        (args.output / "device.log").open("w") as log,
        (args.output / "device.csv").open("w", newline="") as table,
    ):
        writer = csv.writer(table)
        writer.writerow(
            (
                "n",
                "batch",
                "op",
                "device",
                "forced",
                "alias",
                "decomposed",
                "workspace_bytes",
                "rel_l2",
                "status",
            )
        )
        for n, rows, force, expect, alias in cases(args.group):
            env = dict(os.environ, ASDSIP_FFT_REAL_DECOMPOSE=str(int(force)))
            for forward, op in ((True, "r2c"), (False, "c2r")):
                if args.group == "large-output" and not forward:
                    continue
                src, dst = Path(tmp) / "input.bin", Path(tmp) / "output.bin"
                if args.group == "large-output":
                    # Every output bin equals the impulse. An unscaled packed sum would overflow.
                    x = np.zeros((rows, n), dtype=np.float32)
                    x[:, 0] = np.finfo(np.float32).max * 0.625
                    ref = np.full((rows, n // 2 + 1), x[0, 0], dtype=np.complex128)
                else:
                    x, ref = input_data(n, rows, forward)
                x.tofile(src)
                del x
                dst.unlink(missing_ok=True)
                command = [
                    args.bench.resolve(),
                    1,
                    op,
                    n,
                    rows,
                    src,
                    dst,
                    os.devnull,
                    0,
                    0,
                    "standard",
                    n,
                    args.device,
                    int(alias),
                ]
                run = subprocess.run(
                    list(map(str, command)),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                log.write(
                    f"\n{op} N={n} B={rows} forced={int(force)} alias={int(alias)}\n{run.stdout}"
                )
                log.flush()
                tag = f"ASDSIP_REAL_DECOMPOSE N={n} batch={rows} forward={int(forward)} inner={n if n % 2 else n // 2} "
                used = tag in run.stdout
                route_ok = used == expect
                if n in (9001, 18002):
                    route_ok &= "fused_chirp=32768" in run.stdout
                if (n, rows) in ((9001, 33), (18002, 33)):
                    route_ok &= "group_rows=17 tail_rows=16" in run.stdout
                if (n, rows) == (9009, 117):
                    route_ok &= "group_rows=59 tail_rows=58" in run.stdout
                size = re.search(
                    r"^RESULT .*?workspace_bytes=(\d+)", run.stdout, re.MULTILINE
                )
                err = (
                    relative_error(dst, n, rows, forward, ref)
                    if run.returncode == 0 and dst.exists()
                    else None
                )
                ok = (
                    run.returncode == 0
                    and size is not None
                    and route_ok
                    and "input_unchanged=1" in run.stdout
                    and err is not None
                    and err <= (1e-3 if n <= 16384 else 1e-2)
                )
                writer.writerow(
                    (
                        n,
                        rows,
                        op,
                        args.device,
                        int(force),
                        int(alias),
                        int(used),
                        size[1] if size else "",
                        err,
                        "ok" if ok else "failed",
                    )
                )
                table.flush()
                print(n, op, "ok" if ok else "failed", err, flush=True)
                failures += not ok
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
