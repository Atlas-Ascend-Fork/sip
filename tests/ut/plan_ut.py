#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Prepare an exact, architecture-aware GTest plan for the SIP UT executable."""

from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys

# Load the shared selector by path (cleancode G.PSL.03 forbids sys.path mutation)
# under a dedicated module name so it can never shadow a same-named installed module.
_SELECTION_SPEC = importlib.util.spec_from_file_location(
    "sip_pr_test_selection",
    Path(__file__).resolve().parents[1] / "common" / "pr_test_selection.py",
)
_pr_test_selection = importlib.util.module_from_spec(_SELECTION_SPEC)
sys.modules[_SELECTION_SPEC.name] = _pr_test_selection
_SELECTION_SPEC.loader.exec_module(_pr_test_selection)
ManifestError = _pr_test_selection.ManifestError
available_gtests = _pr_test_selection.available_gtests
load_manifest = _pr_test_selection.load_manifest
select_changes = _pr_test_selection.select_changes


def architecture_suites(manifest: dict, arch: str) -> dict[str, list[str]]:
    skips: dict[str, list[str]] = {}
    for name, operator in manifest["operators"].items():
        if arch in operator.get("requires_arch", manifest["default_requires_arch"]):
            continue
        if not operator["ut_suites"]:
            raise ManifestError(f"{name}: architecture-gated operator has no UT suites")
        skips[operator["ut_suites"][0]] = operator["ut_suites"]
    return skips


def write_plan(
    binary: Path,
    test_filter: str | None,
    expected: Path,
    arch: str | None,
    output: Path,
) -> dict:
    manifest = load_manifest()
    compiled = available_gtests(binary)
    declared_cases = set(manifest["ut_arch_cases"])
    missing_arch_cases = sorted(declared_cases - compiled)
    if missing_arch_cases:
        raise ManifestError(
            f"architecture UT declarations are not compiled: {missing_arch_cases}"
        )
    ordered = sorted(available_gtests(binary, test_filter))
    if not ordered:
        raise ManifestError("UT filter selected no compiled tests")
    if arch is None:
        raise ManifestError("UT execution requires explicit architecture detection")
    skipped = architecture_suites(manifest, arch)
    skipped_cases = sorted(
        name
        for name, required in manifest["ut_arch_cases"].items()
        if arch not in required
    )
    negative_names = [
        f"{suite}.*" for suites in skipped.values() for suite in suites
    ] + skipped_cases
    negative = "-" + ":".join(negative_names) if negative_names else ""
    execution_filter = (test_filter or "*") + negative
    # Discover again with the exact runtime filter. This makes the expected list an
    # oracle for missing, additional and duplicate execution records in every shard.
    ordered = sorted(available_gtests(binary, execution_filter, allow_empty=True))
    counts = Counter(ordered)
    if any(count != 1 for count in counts.values()):
        raise ManifestError("UT discovery returned duplicate test names")
    expected.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    expected.write_text("\n".join(ordered) + "\n" if ordered else "", encoding="utf-8")
    payload = {
        "selected": len(ordered),
        "architecture": arch,
        "architecture_skipped_suites": skipped,
        "architecture_skipped_tests": skipped_cases,
        "filter": execution_filter,
        "negative_filter": negative,
    }
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--file-list", type=Path)
    parser.add_argument("--arch", choices=("arch22", "arch35"))
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        text = (
            args.file_list.read_text(encoding="utf-8")
            if args.file_list and args.file_list.is_file()
            else None
        )
        plan = select_changes(text, load_manifest())
        force_full = os.environ.get("UT_FORCE_FULL") == "1"
        payload = write_plan(
            args.binary,
            None if force_full else plan.payload()["ut_filter"] or None,
            args.expected,
            args.arch,
            args.report,
        )
    except (OSError, ManifestError) as exc:
        print(f"UT selection failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
