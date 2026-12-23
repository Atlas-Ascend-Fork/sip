# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Presmoke runs the device pipeline (build, examples, ST) without embedded C++ UT.

The C++ UT binary is a separate CI job; duplicating its execution inside
presmoke doubled device time without adding a new gate (issue: presmoke and UT
are distinct tasks). Host UT (run_host_ut.py) stays in presmoke: it is a pure
host gate that runs in seconds and guards the Python test framework itself.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("target", ("smoke_pr", "smoke_all"))
def test_presmoke_runs_examples_and_st_without_embedded_ut(target):
    source = (ROOT / "build.sh").read_text(encoding="utf-8")
    block = source.split(f'        "{target}")', 1)[1].split(";;", 1)[0]
    # 设备流水线: 内核裁剪 -> 示例编译(build_test.sh 内含并行编译) -> ST;
    # fn_build 整体构建已被 scripts/build_test.sh(ST 示例构建)取代
    commands = [
        "fn_smoke_prune_kernel_targets\n",
        "scripts/build_test.sh",
        "tests/st/run_st.py",
    ]
    positions = [block.index(command) for command in commands]
    assert positions == sorted(positions), block
    # The C++ UT gate is a dedicated CI job; presmoke must not re-run it.
    assert "fn_run_unittest" not in block, block


@pytest.mark.parametrize("target", ("smoke_pr", "smoke_all"))
def test_presmoke_prunes_kernel_targets_after_device_resolution(target):
    source = (ROOT / "build.sh").read_text(encoding="utf-8")
    block = source.split(f'        "{target}")', 1)[1].split(";;", 1)[0]
    # Pruning depends on the SoC resolved by fn_resolve_device_env, so it must
    # stay after it (fn_main resolves devices before dispatching the target).
    assert "fn_smoke_prune_kernel_targets\n" in block
    main_block = source.split("fn_resolve_device_env\n", 1)[1]
    assert "fn_smoke_prune_kernel_targets\n" in main_block


def test_smoke_prune_uses_explicit_escape_hatch_and_fails_safe():
    source = (ROOT / "build.sh").read_text(encoding="utf-8")
    block = source.split("function fn_smoke_prune_kernel_targets()\n", 1)[1].split(
        "\n}", 1
    )[0]
    assert "SMOKE_PRUNE_KERNELS" in block
    assert "BUILD_CONFIG_DIR" in block
    # Unrecognized or missing SoC must keep the full target set.
    assert "return 0" in block


def test_ut_run_invalidates_a_previous_success_report():
    source = (ROOT / "build.sh").read_text(encoding="utf-8")
    block = source.split("function fn_run_unittest()\n", 1)[1].split("\n}", 1)[0]
    assert "rm -f test_detail.xml unittest_result.xml" in block
    assert block.index("rm -f test_detail.xml unittest_result.xml") < block.index(
        "fn_ut_compute_filter"
    )
