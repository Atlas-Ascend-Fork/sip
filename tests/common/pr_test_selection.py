# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Shared, fail-closed PR change selection for SIP UT, ST and smoke tests."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).with_name("cases.json")
DOCUMENT_FILENAMES = {"readme", "changelog", "contributing", "security"}
DOCUMENT_SUFFIXES = {".md", ".rst"}
DOCUMENT_TEXT_FILENAMES = {"license", "notice", "codeowners", "owners"}
STATUS_PATTERN = re.compile(r"^([AMDRCTU])(?:[0-9]+)?\t(.+)$")
ARCHITECTURES = {"arch22", "arch35"}


class ManifestError(ValueError):
    """The test declaration is incomplete or internally inconsistent."""


@dataclass(frozen=True)
class Plan:
    operators: tuple[str, ...]
    full: bool
    documents_only: bool
    reasons: tuple[str, ...]
    manifest: dict

    @property
    def skip_device_tests(self) -> bool:
        return self.documents_only and not self.operators and not self.full

    def payload(self) -> dict:
        selected = (
            []
            if self.skip_device_tests
            else [self.manifest["operators"][name] for name in self.operators]
        )
        return {
            "mode": "full"
            if self.full
            else "documents"
            if self.skip_device_tests
            else "targeted",
            "operators": list(self.operators),
            "reasons": list(self.reasons),
            "ut_filter": gtest_filter(
                f"{suite}.*" for op in selected for suite in op["ut_suites"]
            ),
            "st_filter": gtest_filter(
                test for op in selected for test in operator_st_tests(op)
            ),
            "st_expected": [test for op in selected for test in operator_st_tests(op)],
            "examples": sorted(
                {example for op in selected for example in op["examples"]}
            ),
            "example_mode": "full"
            if self.full or any(not op["examples"] for op in selected)
            else "documents"
            if self.skip_device_tests
            else "targeted",
        }


def load_manifest(path: Path = MANIFEST_PATH, root: Path = ROOT) -> dict:
    """Validate declarations before allowing them to reduce the test scope."""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot load test manifest {path}: {exc}") from exc
    if manifest.get("version") != 1 or not isinstance(manifest.get("operators"), dict):
        raise ManifestError("manifest must have version=1 and an operators object")
    if not manifest["operators"]:
        raise ManifestError("empty operator manifest is forbidden")
    default_arch = manifest.get("default_requires_arch")
    _validate_architectures(default_arch, "default_requires_arch")
    ut_arch_cases = manifest.get("ut_arch_cases")
    if not isinstance(ut_arch_cases, dict):
        raise ManifestError("ut_arch_cases must be an object")
    for test_name, architectures in ut_arch_cases.items():
        _validate_test_name(test_name)
        _validate_architectures(architectures, f"ut_arch_cases.{test_name}")
    for name, operator in manifest["operators"].items():
        _validate_operator_entry(name, operator, default_arch, root)
    _validate_arch_coverage(manifest, default_arch)
    return manifest


def operator_st_tests(operator: dict) -> list[str]:
    """Return the declared precision cases (st_tests list, or legacy st_test)."""
    tests = operator.get("st_tests")
    if tests is not None:
        return list(tests)
    return [operator["st_test"]]


def _validate_operator_entry(
    name: str, operator: dict, default_arch: object, root: Path
) -> None:
    required = {"paths", "ut_suites", "st_test", "st_tests", "examples"}
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise ManifestError(f"invalid operator name: {name}")
    if not set(operator).issubset(required | {"requires_arch"}):
        raise ManifestError(
            f"{name}: allowed keys are {sorted(required | {'requires_arch'})}"
        )
    has_st_tests = "st_tests" in operator
    has_st_test = "st_test" in operator
    if not (has_st_tests or has_st_test):
        raise ManifestError(f"{name}: st_tests (or st_test) is required")
    if has_st_tests:
        st_tests = operator["st_tests"]
        if (
            not isinstance(st_tests, list)
            or not st_tests
            or not all(isinstance(item, str) for item in st_tests)
        ):
            raise ManifestError(f"{name}.st_tests must be a non-empty list of strings")
    else:
        _validate_test_name(operator["st_test"])
    for key in ("paths", "ut_suites", "examples"):
        if key in operator and (
            not isinstance(operator[key], list)
            or not all(isinstance(item, str) for item in operator[key])
        ):
            raise ManifestError(f"{name}.{key} must be a list of strings")
    if not operator["paths"]:
        raise ManifestError(f"{name}: at least one source path is required")
    if not operator["ut_suites"]:
        raise ManifestError(f"{name}: at least one UT suite is required")
    for suite in operator["ut_suites"]:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", suite):
            raise ManifestError(f"{name}: invalid UT suite {suite!r}")
    for test_name in operator_st_tests(operator):
        _validate_test_name(test_name)
        suite = test_name.split("/", 1)[-1].split(".", 1)[0]
        if suite not in operator["ut_suites"]:
            raise ManifestError(f"{name}: ST suite must be registered in ut_suites")
    for prefix in operator["paths"]:
        _validate_relative_path(prefix)
        if not (root / prefix).exists():
            raise ManifestError(f"{name}: missing declared path {prefix}")
    for example in operator["examples"]:
        if not (root / "example" / example).is_file():
            raise ManifestError(f"{name}: missing example {example}")


def _validate_arch_coverage(manifest: dict, default_arch: object) -> None:
    ut_arch_cases = manifest["ut_arch_cases"]
    declared_suites = {
        suite
        for operator in manifest["operators"].values()
        for suite in operator["ut_suites"]
    }
    for operator in manifest["operators"].values():
        _validate_operator_arch_cases(operator, default_arch, ut_arch_cases)
    for test_name in ut_arch_cases:
        if test_name.split(".", 1)[0] not in declared_suites:
            raise ManifestError(f"ut_arch_cases has undeclared UT suite: {test_name}")


def _validate_operator_arch_cases(
    operator: dict, default_arch: object, ut_arch_cases: dict
) -> None:
    required_arch = operator.get("requires_arch", default_arch)
    if required_arch == default_arch:
        return
    for suite in operator["ut_suites"]:
        if not any(
            test.startswith(f"{suite}.") and test in ut_arch_cases
            for test in ut_arch_cases
        ):
            raise ManifestError(
                f"{suite}: architecture skip requires explicit ut_arch_cases coverage"
            )


def _validate_architectures(value: object, field: str) -> None:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or item not in ARCHITECTURES for item in value)
        or len(set(value)) != len(value)
    ):
        raise ManifestError(
            f"{field} must contain unique entries from {sorted(ARCHITECTURES)}"
        )


def _validate_test_name(value: str) -> None:
    # GTest 值参数化用例的注册名为 Prefix/Suite.Case/<index>, 与普通用例一样精确声明
    if not isinstance(value, str) or not re.fullmatch(
        r"([A-Za-z_][A-Za-z0-9_]*/)?[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*(/[0-9]+)?",
        value,
    ):
        raise ManifestError(f"invalid exact GTest name: {value!r}")


def _validate_relative_path(value: str) -> None:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or "." in path.parts
        or "\\" in value
        or any(character.isspace() for character in value)
    ):
        raise ManifestError(f"unsafe or ambiguous repository path: {value!r}")


def parse_file_list(text: str) -> tuple[list[str], list[str]]:
    """Parse CI status/file records; ambiguous records force full testing."""
    paths: list[str] = []
    errors: list[str] = []
    for number, original in enumerate(text.splitlines(), 1):
        line = original.rstrip("\r")
        if not line.strip():
            continue
        candidates = [line]
        match = STATUS_PATTERN.match(line)
        if match:
            candidates = match.group(2).split("\t")
            if match.group(1) == "R" and len(candidates) != 2:
                errors.append(f"line {number}: rename must contain old and new paths")
                continue
        for candidate in candidates:
            try:
                _validate_relative_path(candidate)
            except ManifestError as exc:
                errors.append(f"line {number}: {exc}")
                continue
            paths.append(candidate)
    return paths, errors


def select_changes(text: str | None, manifest: dict) -> Plan:
    if text is None or not text.strip():
        return _full_plan(manifest, "PR file list is absent or empty")
    paths, errors = parse_file_list(text)
    if errors:
        return _full_plan(manifest, *errors)
    if not paths:
        return _full_plan(manifest, "PR file list contains no usable paths")
    operators = manifest["operators"]
    non_documents = [
        path
        for path in paths
        if not (
            PurePosixPath(path).suffix.lower() in DOCUMENT_SUFFIXES
            or (
                PurePosixPath(path).suffix.lower() == ".txt"
                and PurePosixPath(path).stem.lower() in DOCUMENT_FILENAMES
            )
            or PurePosixPath(path).name.lower() in DOCUMENT_TEXT_FILENAMES
        )
    ]
    if not non_documents:
        return Plan((), False, True, ("only documentation changed",), manifest)
    selected: set[str] = set()
    reasons: list[str] = []
    for path in non_documents:
        matches = {
            name
            for name, operator in operators.items()
            if any(
                path == prefix or path.startswith(prefix.rstrip("/") + "/")
                for prefix in operator["paths"]
            )
        }
        if not matches:
            return _full_plan(
                manifest, f"public or unknown path requires full testing: {path}"
            )
        selected.update(matches)
        reasons.append(f"{path} -> {','.join(sorted(matches))}")
    return Plan(tuple(sorted(selected)), False, False, tuple(reasons), manifest)


def _full_plan(manifest: dict, *reasons: str) -> Plan:
    return Plan(
        tuple(sorted(manifest["operators"])), True, False, tuple(reasons), manifest
    )


def gtest_filter(names: Iterable[str]) -> str:
    return ":".join(sorted(set(names)))


def parse_gtest_listing(text: str) -> set[str]:
    """Read suite and case names before GTest's optional parameter annotations."""
    tests = set()
    suite = ""
    for line in text.splitlines():
        fields = line.split(maxsplit=1)
        if not fields:
            continue
        name = fields[0]
        if not line[0].isspace() and name.endswith("."):
            suite = name
        elif suite and line.startswith("  "):
            case, separator, index = name.partition("/")
            if (
                name.isascii()
                and case.isidentifier()
                and (not separator or index.isdecimal())
            ):
                tests.add(suite + name)
    return tests


def available_gtests(
    binary: Path, test_filter: str | None = None, allow_empty: bool = False
) -> set[str]:
    """Return compiled GTests; only explicit callers may accept an empty filter result."""
    command = [str(binary), "--gtest_list_tests"]
    if test_filter:
        command.append(f"--gtest_filter={test_filter}")
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        # 调用方 except (OSError, ManifestError) 兜不住 SubprocessError 体系
        # (issue #888)：非零退出/超时统一转 ManifestError, 保持 fail-closed 语义
        raise ManifestError(
            f"listing tests from {binary} timed out after {exc.timeout}s"
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = " ".join((exc.stderr or "").split())[:200]
        raise ManifestError(
            f"listing tests from {binary} failed with exit code "
            f"{exc.returncode}: {detail or 'no stderr captured'}"
        ) from exc
    tests = parse_gtest_listing(completed.stdout)
    if not tests and not allow_empty:
        raise ManifestError(f"no tests listed by {binary}")
    return tests


def verify_compiled_tests(manifest: dict, binary: Path) -> None:
    compiled = available_gtests(binary)
    for name, operator in manifest["operators"].items():
        for test_name in operator_st_tests(operator):
            if test_name not in compiled:
                raise ManifestError(f"{name}: precision test not compiled: {test_name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file-list", type=Path, help="CI pr_filelist.txt; absent means full testing"
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--field",
        choices=(
            "operators",
            "ut_filter",
            "st_filter",
            "examples",
            "example_mode",
            "mode",
        ),
    )
    parser.add_argument(
        "--validate", action="store_true", help="validate declarations only"
    )
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        if args.validate:
            print(
                f"validated {len(manifest['operators'])} operator precision declarations"
            )
            return 0
        text = (
            args.file_list.read_text(encoding="utf-8")
            if args.file_list and args.file_list.is_file()
            else None
        )
        payload = select_changes(text, manifest).payload()
    except (ManifestError, OSError) as exc:
        print(f"test-selection error: {exc}", file=sys.stderr)
        return 2
    value = payload if args.field is None else payload[args.field]
    if isinstance(value, list):
        print("\n".join(value))
    else:
        print(
            json.dumps(value, ensure_ascii=False, indent=2)
            if args.field is None
            else value
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
