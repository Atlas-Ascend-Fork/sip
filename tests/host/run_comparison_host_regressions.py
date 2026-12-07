# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the comparison CLI Host regressions on POSIX pre-commit runners."""

from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TEST_FILES = (
    "tests/host/test_comparison_file_lists.py",
    "tests/host/test_comparison_array_counts.py",
)


def main() -> None:
    if os.name != "posix":
        print("SKIP: comparison CLI Host tests require POSIX process APIs.")
        return

    os.chdir(ROOT)
    os.execv(
        sys.executable,
        [sys.executable, "-m", "pytest", "-q", *TEST_FILES],
    )


if __name__ == "__main__":
    main()
