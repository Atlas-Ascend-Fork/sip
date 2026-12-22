# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Presmoke entry points must execute UT, not merely compile its binary."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("target", ("smoke_pr", "smoke_all"))
def test_presmoke_executes_ut_before_examples_and_st(target):
    source = (ROOT / "build.sh").read_text(encoding="utf-8")
    block = source.split(f'        "{target}")', 1)[1].split(";;", 1)[0]
    commands = [
        "fn_build\n",
        "fn_run_unittest\n",
        "scripts/build_test.sh",
        "tests/st/run_st.py",
    ]
    positions = [block.index(command) for command in commands]
    assert positions == sorted(positions), block


def test_ut_run_invalidates_a_previous_success_report():
    source = (ROOT / "build.sh").read_text(encoding="utf-8")
    block = source.split("function fn_run_unittest()\n", 1)[1].split("\n}", 1)[0]
    assert "rm -f test_detail.xml unittest_result.xml" in block
    assert block.index("rm -f test_detail.xml unittest_result.xml") < block.index(
        "fn_ut_compute_filter"
    )
