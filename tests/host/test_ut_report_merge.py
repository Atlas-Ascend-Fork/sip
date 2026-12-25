# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""UT sharding must never turn missing, duplicate, skipped or zero tests into success."""

import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "sip_ut_reports", ROOT / "tests/ut/merge_reports.py"
)
REPORTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORTS)


def write_xml(path, cases):
    records = []
    for name, detail, attrs in cases:
        suite, test = name.split(".", 1)
        records.append(
            f'<testsuite name="{suite}" tests="1"><testcase classname="{suite}" name="{test}" '
            f'time="0.25" {attrs}>{detail}</testcase></testsuite>'
        )
    path.write_text(
        f'<?xml version="1.0"?><testsuites tests="{len(cases)}">{"".join(records)}</testsuites>',
        encoding="utf-8",
    )


def test_merge_accounts_for_every_discovered_test(tmp_path):
    expected = tmp_path / "expected.txt"
    expected.write_text("Suite.One\nSuite.Two\n", encoding="utf-8")
    first = tmp_path / "first.xml"
    second = tmp_path / "second.xml"
    write_xml(first, [("Suite.One", "", 'status="run" result="completed"')])
    write_xml(second, [("Suite.Two", "", 'status="run" result="completed"')])
    output = tmp_path / "merged.xml"
    assert REPORTS.merge_reports([first, second], expected, output) == {
        "tests": 2,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
    }
    assert output.is_file()


@pytest.mark.parametrize(
    "records, match",
    [
        ([], "missing tests"),
        ([("Suite.Other", "", "")], "missing tests.*unexpected tests"),
        ([("Suite.One", '<failure message="bad"/>', "")], "not clean"),
        ([("Suite.One", '<error message="bad"/>', "")], "not clean"),
        ([("Suite.One", "<skipped/>", "")], "not clean"),
        ([("Suite.One", "", 'status="notrun"')], "not clean"),
    ],
)
def test_bad_execution_is_rejected(tmp_path, records, match):
    expected = tmp_path / "expected.txt"
    expected.write_text("Suite.One\n", encoding="utf-8")
    shard = tmp_path / "shard.xml"
    write_xml(shard, records)
    with pytest.raises(REPORTS.UtReportError, match=match):
        REPORTS.merge_reports([shard], expected, tmp_path / "merged.xml")


def test_gate_error_names_failed_and_skipped_tests(tmp_path):
    expected = tmp_path / "expected.txt"
    expected.write_text("Suite.One\nSuite.Two\n", encoding="utf-8")
    shard = tmp_path / "shard.xml"
    write_xml(
        shard,
        [
            (
                "Suite.One",
                '<failure message="C[2][2] NaN" type="assert">detail</failure>',
                "",
            ),
            ("Suite.Two", "<skipped/>", ""),
        ],
    )
    with pytest.raises(REPORTS.UtReportError) as excinfo:
        REPORTS.merge_reports([shard], expected, tmp_path / "merged.xml")
    message = str(excinfo.value)
    assert "failed tests:" in message
    assert "Suite.One" in message
    assert "C[2][2] NaN" in message
    assert "skipped tests:" in message
    assert "Suite.Two" in message


def test_duplicate_missing_and_invalid_xml_are_rejected(tmp_path):
    expected = tmp_path / "expected.txt"
    expected.write_text("Suite.One\n", encoding="utf-8")
    shard = tmp_path / "shard.xml"
    write_xml(shard, [("Suite.One", "", ""), ("Suite.One", "", "")])
    with pytest.raises(REPORTS.UtReportError, match="exactly once"):
        REPORTS.merge_reports([shard], expected, tmp_path / "merged.xml")
    shard.write_text("not xml", encoding="utf-8")
    with pytest.raises(REPORTS.UtReportError, match="invalid or missing"):
        REPORTS.merge_reports([shard], expected, tmp_path / "merged.xml")
    with pytest.raises(REPORTS.UtReportError, match="invalid or missing"):
        REPORTS.merge_reports(
            [tmp_path / "absent.xml"], expected, tmp_path / "merged.xml"
        )


def test_gtest_1_14_skip_case_is_counted_once(tmp_path):
    # GTest 1.14 skip 记录 result="skipped" 且带 <skipped> 子元素, 修复前两路各计一次(issue #887)
    expected = tmp_path / "expected.txt"
    expected.write_text("Suite.Skip\n", encoding="utf-8")
    shard = tmp_path / "shard.xml"
    write_xml(shard, [("Suite.Skip", "<skipped/>", 'status="run" result="skipped"')])
    with pytest.raises(REPORTS.UtReportError, match=r"'skipped': 1") as excinfo:
        REPORTS.merge_reports([shard], expected, tmp_path / "merged.xml")
    assert "skipped tests:" in str(excinfo.value)
    assert "Suite.Skip" in str(excinfo.value)
    root = ET.parse(tmp_path / "merged.xml").getroot()
    assert root.get("skipped") == "1"
    suite = root.find("testsuite")
    assert suite.get("skipped") == "1"


def test_notrun_status_without_skip_child_is_fallback_counted(tmp_path):
    # status 兜底路径保留: 无 <skipped> 子元素的 notrun 用例仍计 1
    expected = tmp_path / "expected.txt"
    expected.write_text("Suite.One\n", encoding="utf-8")
    shard = tmp_path / "shard.xml"
    write_xml(shard, [("Suite.One", "", 'status="notrun"')])
    with pytest.raises(REPORTS.UtReportError, match=r"'skipped': 1"):
        REPORTS.merge_reports([shard], expected, tmp_path / "merged.xml")
    root = ET.parse(tmp_path / "merged.xml").getroot()
    assert root.get("skipped") == "1"
    suite = root.find("testsuite")
    assert suite.get("skipped") == "1"


@pytest.mark.parametrize("tag", ["failure", "error"])
def test_multiple_diagnostics_count_one_case(tmp_path, tag):
    expected = tmp_path / "expected.txt"
    expected.write_text("Suite.One\n", encoding="utf-8")
    shard = tmp_path / "shard.xml"
    output = tmp_path / "merged.xml"
    details = f'<{tag} message="first"/><{tag} message="second"/>'
    write_xml(shard, [("Suite.One", details, "")])
    with pytest.raises(REPORTS.UtReportError, match="not clean"):
        REPORTS.merge_reports([shard], expected, output)
    root = ET.parse(output).getroot()
    assert root.get(tag + "s") == "1"
    assert root.find("testsuite").get(tag + "s") == "1"
    assert len(root.findall(".//" + tag)) == 2
