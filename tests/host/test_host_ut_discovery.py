# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host test discovery must not silently lose newly added regression files."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "host_ut", ROOT / "tests/host/run_host_ut.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_discovery_includes_all_current_host_regressions():
    tests = set(MODULE.collect_host_tests())
    assert {
        "tests/host/test_comparison_file_lists.py",
        "tests/host/test_comparison_array_counts.py",
        "tests/host/test_fft_example_comparison_status.py",
        "tests/host/test_pr_test_selection.py",
        "tests/host/test_st_runner.py",
        "tests/test_build_util_opkey.py",
        "tests/ut/framework/test_util/test_filter_tool.py",
    } <= tests


def test_legacy_shell_selector_test_is_not_a_second_source_of_truth():
    assert "tests/test_smoke_pr_filelist.py" not in MODULE.collect_host_tests()
