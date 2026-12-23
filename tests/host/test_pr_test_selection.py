# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host-only tests for the shared fail-closed PR test selector."""

import importlib.util
from pathlib import Path
import sys

import pytest

# Load the selector by file path (cleancode G.PSL.03 forbids sys.path mutation)
# under a dedicated name so it can never shadow a same-named installed module.
_SPEC = importlib.util.spec_from_file_location(
    "sip_pr_test_selection",
    Path(__file__).resolve().parents[1] / "common" / "pr_test_selection.py",
)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
ManifestError = _MODULE.ManifestError
load_manifest = _MODULE.load_manifest
parse_file_list = _MODULE.parse_file_list
select_changes = _MODULE.select_changes


@pytest.fixture(scope="module")
def manifest():
    return load_manifest()


def test_all_declarations_and_example_paths_exist(manifest):
    assert len(manifest["operators"]) >= 40
    for name, operator in manifest["operators"].items():
        st_tests = operator["st_tests"]
        assert isinstance(st_tests, list) and st_tests
        for test_name in st_tests:
            assert test_name.count(".") == 1
            assert "Negative" not in test_name
            assert "Guard" not in test_name
        assert operator.get("requires_arch", manifest["default_requires_arch"])
        if name in {"fft_shift", "ifft_shift"}:
            assert operator["requires_arch"] == ["arch35"]


def test_missing_empty_and_whitespace_lists_fail_closed(manifest):
    for text in (None, "", " \n\r\n"):
        plan = select_changes(text, manifest)
        assert plan.full
        assert len(plan.operators) == len(manifest["operators"])


def test_documents_are_skipped_but_source_is_not(manifest):
    assert select_changes("README.md\r\ndocs/guide.rst\n", manifest).skip_device_tests
    assert not select_changes("core/blas/dot.cpp\n", manifest).full
    assert select_changes("CMakeLists.txt\n", manifest).full


def test_common_unknown_and_ambiguous_paths_run_everything(manifest):
    for text in (
        "CMakeLists.txt\n",
        "include/blas_api.h\n",
        "core/utils/the_tensor.cpp\n",
        "ops/blas/dot/file name.cpp\n",
        "../outside.cpp\n",
    ):
        assert select_changes(text, manifest).full, text


def test_status_rename_and_crlf_records_are_supported(manifest):
    paths, errors = parse_file_list(
        "M\tops/base/mul/mul.cpp\r\nR100\told.md\tdocs/new.md\n"
    )
    assert not errors
    plan = select_changes(
        "M\tops/base/mul/mul.cpp\r\nR100\told.md\tdocs/new.md\n", manifest
    )
    assert plan.operators == ("mul",)
    assert paths == ["ops/base/mul/mul.cpp", "old.md", "docs/new.md"]


def test_shared_source_selects_all_interfaces_not_substring_matches(manifest):
    plan = select_changes("core/blas/copy.cpp\n", manifest)
    assert plan.operators == ("ccopy", "scopy")
    st_filter = plan.payload()["st_filter"]
    # st_filter 由两个算子的全部 st_tests 组成(各含 golden + 20 条泛化 sweep)
    assert "TestBlasCcopy.TestCcopyCase0" in st_filter
    assert "TestBlasScopy.TestScopyCase0" in st_filter
    assert "Generalized/TestBlasCcopy.Sweep/0" in st_filter
    assert "Generalized/TestBlasScopy.Sweep/0" in st_filter
    assert len(plan.payload()["st_expected"]) >= 42
    plan = select_changes("ops/blas/dot/dot.cpp\n", manifest)
    assert plan.operators == ("cdotc", "cdotu", "sdot")


def test_cross_domain_changes_keep_all_selected_operators(manifest):
    plan = select_changes("ops/base/mul/x.cpp\nops/fft/c2c/dft/x.cpp\n", manifest)
    assert not plan.full
    assert plan.operators == ("fft_c2c_1d", "mul")


def test_ut_filter_targets_complete_suites_and_st_keeps_exact_cases(manifest):
    payload = select_changes("ops/base/mul/x.cpp\n", manifest).payload()
    assert payload["ut_filter"] == "TestOpAsdMul.*"
    # st_tests 列表: 既有 golden 用例 + 每算子 20 条泛化 sweep, 均为精确名
    assert payload["st_expected"][0] == "TestOpAsdMul.TestAsdMulComplex64Case0"
    assert len(payload["st_expected"]) == 20
    assert "TestOpAsdMul.TestAsdMulComplex64Case0" in payload["st_filter"]
    assert "Generalized/TestOpAsdMul.SweepComplex64/0" in payload["st_filter"]


def test_st_and_examples_have_explicit_targeted_semantics(manifest):
    payload = select_changes("ops/base/mul/x.cpp\n", manifest).payload()
    assert payload["example_mode"] == "targeted"
    assert len(payload["examples"]) == 2
    assert payload["st_expected"][0] == "TestOpAsdMul.TestAsdMulComplex64Case0"
    assert len(payload["st_expected"]) == 20
    assert (
        select_changes("ops/base/conj/x.cpp\n", manifest).payload()["example_mode"]
        == "full"
    )


def test_manifest_rejects_missing_paths_and_bad_test_names(tmp_path, manifest):
    # Use a real serialized declaration to test both missing paths and malformed GTest names.
    import json

    path = tmp_path / "cases.json"
    manifest["operators"]["mul"]["paths"].append("does/not/exist")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ManifestError, match="missing declared path"):
        load_manifest(path)
    manifest["operators"]["mul"]["paths"].pop()
    manifest["operators"]["mul"]["st_tests"][0] = "TestOpAsdMul.*"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ManifestError, match="invalid exact GTest"):
        load_manifest(path)
