#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run every SIP Host regression; no CANN installation or NPU is required."""

from __future__ import annotations

import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DISCOVERY_ROOTS = (
    ROOT / "tests/host",
    ROOT / "tests",
    ROOT / "tests/ut/framework/test_util",
)


def collect_host_tests() -> list[str]:
    files: set[Path] = set()
    for directory in DISCOVERY_ROOTS:
        files.update(directory.glob("test_*.py"))
    files.discard(ROOT / "tests/host/run_host_ut.py")
    # This legacy file extracts a deleted shell selector. Its cases are superseded by
    # tests/host/test_pr_test_selection.py and must not retain a second source of truth.
    files.discard(ROOT / "tests/test_smoke_pr_filelist.py")
    return [str(path.relative_to(ROOT)) for path in sorted(files)]


def main() -> None:
    if os.name != "posix":
        print("SKIP: SIP Host tests require POSIX process APIs.")
        return
    tests = collect_host_tests()
    if not tests:
        raise RuntimeError("Host test discovery returned no tests")
    os.chdir(ROOT)
    os.execv(sys.executable, [sys.executable, "-m", "pytest", "-q", *tests])


if __name__ == "__main__":
    main()
