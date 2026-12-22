# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Architecture-aware UT planning must match the exact runtime GTest filter."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "sip_ut_plan", ROOT / "tests/ut/plan_ut.py"
)
PLAN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PLAN)


def fake_discovery(test_filter=None):
    available = {
        "Suite.One",
        "Suite.Two",
        *PLAN.load_manifest()["ut_arch_cases"],
        "TestFftShift.TestShiftEvenEven",
        "TestFftShiftNegative.TestShiftTensorDimOverflowRejected",
        "TestIfftShift.TestShiftScaleOddOdd",
        "TestIfftShiftNegative.TestIfftShiftRequiredInOverflowRejected",
    }
    if test_filter is None:
        return available
    return {
        name
        for name in available
        if (test_filter.startswith("Suite.*") and name.startswith("Suite."))
        or (
            test_filter.startswith("*")
            and "Shift" not in name
            and "Cancellation" not in name
        )
    }


def mock_discovery(monkeypatch):
    calls = []

    def discover(binary, test_filter=None, allow_empty=False):
        calls.append((test_filter, allow_empty))
        if test_filter == "TestFftShift.*":
            return {"TestFftShift.TestShiftEvenEven"}
        if test_filter and test_filter.startswith("TestFftShift.*-"):
            assert allow_empty
            return set()
        return fake_discovery(test_filter)

    monkeypatch.setattr(PLAN, "available_gtests", discover)
    return calls


def test_targeted_filter_and_expected_list_use_same_semantics(tmp_path, monkeypatch):
    calls = mock_discovery(monkeypatch)
    payload = PLAN.write_plan(
        Path("unused"),
        "Suite.*",
        tmp_path / "expected.txt",
        "arch22",
        tmp_path / "plan.json",
    )
    assert payload["selected"] == 2
    assert calls[1] == ("Suite.*", False)
    assert (tmp_path / "expected.txt").read_text(
        encoding="utf-8"
    ) == "Suite.One\nSuite.Two\n"


def test_only_non_target_arch_selection_is_an_explicit_empty_plan(
    tmp_path, monkeypatch
):
    calls = mock_discovery(monkeypatch)
    payload = PLAN.write_plan(
        Path("unused"),
        "TestFftShift.*",
        tmp_path / "expected.txt",
        "arch22",
        tmp_path / "plan.json",
    )
    assert payload["selected"] == 0
    assert payload["filter"].startswith("TestFftShift.*-")
    assert "TestFftShift.TestShiftEvenEven" in payload["architecture_skipped_tests"]
    assert (tmp_path / "expected.txt").read_text(encoding="utf-8") == ""
    assert calls[0] == (None, False)
    assert calls[1] == ("TestFftShift.*", False)
    assert calls[2][0].startswith("TestFftShift.*-")
    assert calls[2][1] is True


def test_full_plan_requires_known_architecture(tmp_path, monkeypatch):
    calls = mock_discovery(monkeypatch)
    with pytest.raises(PLAN.ManifestError, match="requires explicit architecture"):
        PLAN.write_plan(
            Path("unused"), None, tmp_path / "expected", None, tmp_path / "plan"
        )
    assert calls == [(None, False), (None, False)]
