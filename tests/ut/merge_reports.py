#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Merge GTest shards only when their exact execution records match discovery."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


class UtReportError(ValueError):
    """The process status cannot compensate for an incomplete or failed XML report."""


def read_shard(path: Path) -> tuple[ET.Element, list[tuple[str, ET.Element]]]:
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UtReportError(f"invalid or missing UT XML {path}: {exc}") from exc
    if root.tag != "testsuites":
        raise UtReportError(f"unexpected UT XML root in {path}: {root.tag}")
    cases = [(case, case) for case in root.findall("./testsuite/testcase")]
    if int(root.get("tests", "-1")) != len(cases):
        raise UtReportError(f"UT XML test count does not match records in {path}")
    return root, cases


def test_name(case: ET.Element) -> str:
    suite = case.get("classname", "")
    name = case.get("name", "")
    if not suite or not name:
        raise UtReportError("UT testcase must have both classname and name")
    return f"{suite}.{name}"


def _read_expected(expected_path: Path) -> set[str]:
    try:
        return {
            line.strip()
            for line in expected_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    except OSError as exc:
        raise UtReportError(
            f"cannot read expected UT list {expected_path}: {exc}"
        ) from exc


def _failure_snippet(case: ET.Element) -> str:
    """First compact lines of the gtest failure/error message, for CI logs."""
    snippets = []
    for tag in ("failure", "error"):
        for node in case.findall(tag):
            text = " ".join((node.get("message") or node.text or "").split())
            if text:
                snippets.append(text[:200])
    return " | ".join(snippets)


def _merge_shards(
    shard_paths: list[Path],
) -> tuple[ET.Element, list[str], int, int, int, list[str], list[str]]:
    merged: ET.Element | None = None
    observed: list[str] = []
    failures = errors = skipped = 0
    failed_names: list[str] = []
    skipped_names: list[str] = []
    for path in shard_paths:
        root, cases = read_shard(path)
        if merged is None:
            merged = root
        else:
            for suite in root.findall("testsuite"):
                merged.append(suite)
        for _, case in cases:
            name = test_name(case)
            observed.append(name)
            status_not_run = (
                case.get("status", "run") != "run"
                or case.get("result", "completed") != "completed"
            )
            has_skip_child = bool(case.findall("skipped"))
            # GTest 1.14 skip 用例同时携带 result="skipped" 与 <skipped> 子元素，
            # 两路都累加会把同一个 skip 计 2(issue #887)：以 <skipped> 子元素为准，
            # status 判定仅在其缺省时兜底
            if status_not_run and not has_skip_child:
                skipped += 1
            failures += case.find("failure") is not None
            errors += case.find("error") is not None
            skipped += len(case.findall("skipped"))
            if case.findall("failure") or case.findall("error"):
                snippet = _failure_snippet(case)
                failed_names.append(f"{name}: {snippet}" if snippet else name)
            elif status_not_run or has_skip_child:
                skipped_names.append(name)
    if merged is None:
        raise UtReportError("no UT shard XML produced a parseable root element")
    return (
        merged,
        observed,
        failures,
        errors,
        skipped,
        failed_names,
        skipped_names,
    )


def _check_execution(observed: list[str], expected: set[str]) -> None:
    counts = Counter(observed)
    missing = sorted(expected - set(observed))
    unexpected = sorted(set(observed) - expected)
    duplicates = sorted(name for name, count in counts.items() if count != 1)
    problems = []
    if missing:
        problems.append(f"missing tests: {missing}")
    if unexpected:
        problems.append(f"unexpected tests: {unexpected}")
    if duplicates:
        problems.append(f"tests not executed exactly once: {duplicates}")
    if problems:
        raise UtReportError("; ".join(problems))


def _renumber_suites(merged: ET.Element) -> None:
    for suite in merged.findall("testsuite"):
        cases = suite.findall("testcase")
        suite.set("tests", str(len(cases)))
        suite.set(
            "failures", str(sum(case.find("failure") is not None for case in cases))
        )
        suite.set("errors", str(sum(case.find("error") is not None for case in cases)))
        suite.set(
            "skipped",
            str(
                sum(
                    len(case.findall("skipped"))
                    + int(
                        (
                            case.get("status", "run") != "run"
                            or case.get("result", "completed") != "completed"
                        )
                        and not case.findall("skipped")
                    )
                    for case in cases
                )
            ),
        )
        suite.set("time", f"{sum(float(case.get('time', 0)) for case in cases):.3f}")


def _write_merged_report(
    merged: ET.Element, output: Path, summary: dict[str, int]
) -> None:
    merged.set("disabled", "0")
    for key, value in summary.items():
        merged.set(key, str(value))
    merged.set(
        "time",
        f"{sum(float(suite.get('time', 0)) for suite in merged.findall('testsuite')):.3f}",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(merged).write(output, encoding="utf-8", xml_declaration=True)


def merge_reports(
    shard_paths: list[Path], expected_path: Path, output: Path
) -> dict[str, int]:
    expected = _read_expected(expected_path)
    if not shard_paths:
        raise UtReportError("no UT shard XML was supplied")
    if not expected:
        raise UtReportError("zero tests selected; refusing a zero-test UT pass")
    merged, observed, failures, errors, skipped, failed_names, skipped_names = (
        _merge_shards(shard_paths)
    )
    _check_execution(observed, expected)
    _renumber_suites(merged)
    summary = {
        "tests": len(observed),
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
    }
    _write_merged_report(merged, output, summary)
    if failures or errors or skipped:
        details = ""
        if failed_names:
            details += f"; failed tests: {failed_names}"
        if skipped_names:
            details += f"; skipped tests: {skipped_names}"
        raise UtReportError(f"UT execution is not clean: {summary}{details}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected",
        type=Path,
        required=True,
        help="exact discovered test names, one per line",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        summary = merge_reports(args.shards, args.expected, args.output)
    except UtReportError as exc:
        print(f"UT report gate failed: {exc}", file=sys.stderr)
        return 1
    print(f"UT report verified: {summary}, shards={len(args.shards)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
