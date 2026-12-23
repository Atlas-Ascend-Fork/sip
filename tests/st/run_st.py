#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Execute declared SIP precision cases and report only actually executed tests."""

from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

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
load_manifest = _pr_test_selection.load_manifest
select_changes = _pr_test_selection.select_changes

ARCHITECTURE_NAMES = ("arch22", "arch35")
# A310/A5x family boards whose board id alone identifies the arch22 line.
ARCH22_BOARD_IDS = {"0x32", "0x62", "0x63", "0x64", "0x65", "0x66", "0x67"}


def _classify_chip(chip_name: str) -> str:
    name = re.sub(r"^ascend[-_]?", "", chip_name.lower())
    if name.startswith(("910b", "910_93")):
        return "arch22"
    if name.startswith("950"):
        return "arch35"
    raise ManifestError(
        f"unsupported NPU chip name {chip_name}; add an explicit arch mapping"
    )


def _arch_from_board_report(text: str) -> str | None:
    """Classify one ``npu-smi info -t board`` report; None names no chip."""
    normalized = re.sub(r"\s+", "", text).lower()
    chips = list(dict.fromkeys(re.findall(r"chipname:([^:\r\n]+)", normalized)))
    if len(chips) > 1:
        raise ManifestError(f"board report names multiple chips {chips}")
    if chips:
        return _classify_chip(chips[0])
    board_ids = set(re.findall(r"boardid:(0x[0-9a-f]+)", normalized))
    if len(board_ids) == 1 and board_ids <= ARCH22_BOARD_IDS:
        return "arch22"
    return None


def _arch_from_device_table(text: str) -> str | None:
    """Fallback: the plain ``npu-smi info`` table lists every visible chip."""
    arches = {
        _classify_chip(match.group(1))
        for match in re.finditer(
            r"^\|\s*\d+\s+((?:[0-9]|[Aa]scend)[0-9A-Za-z_\-]*)\s{2,}\|",
            text,
            re.MULTILINE,
        )
    }
    if len(arches) == 1:
        return arches.pop()
    return None


def _probe_npu_smi(command: list[str], runner) -> tuple[str | None, str | None]:
    """Run one npu-smi probe; return (stdout, error) without raising."""
    try:
        result = runner(command, check=True, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        stderr = (getattr(exc, "stderr", "") or "").strip()
        return None, stderr.splitlines()[-1] if stderr else str(exc)
    return result.stdout, None


def detect_arch(device_id: int, runner=subprocess.run) -> str:
    """Identify the execution SoC; never guess an architecture on probe failure.

    CI containers map only some NPUs to a job and the ACL device id can differ
    from the npu-smi physical board id (a valid ACL device 0 made npu-smi exit
    215 in the UT job), so probing only the requested id is not enough. Probe
    in order: requested id, remaining npu-smi ids, the aggregate device table,
    then the ACL runtime SoC version exported by build.sh, and allow
    ASDSIP_ARCH as an explicit override. Unknown chips, no supported chip or
    contradictory architectures still fail closed.
    """
    override = os.environ.get("ASDSIP_ARCH", "").strip()
    if override:
        if override not in ARCHITECTURE_NAMES:
            raise ManifestError(
                f"ASDSIP_ARCH must be one of {' or '.join(ARCHITECTURE_NAMES)},"
                f" got {override}"
            )
        return override
    errors: list[str] = []
    other_ids = [i for i in range(8) if i != device_id]
    for board_id in [device_id] + other_ids:
        output, failure = _probe_npu_smi(
            ["npu-smi", "info", "-t", "board", "-i", str(board_id), "-c", "0"],
            runner,
        )
        if failure is not None:
            errors.append(f"board {board_id}: {failure}")
            continue
        try:
            arch = _arch_from_board_report(output)
        except ManifestError as exc:
            raise ManifestError(
                f"cannot identify NPU architecture for device {device_id}: {exc}"
            ) from exc
        if arch is not None:
            return arch
    output, failure = _probe_npu_smi(["npu-smi", "info"], runner)
    if failure is None:
        try:
            arch = _arch_from_device_table(output)
        except ManifestError as exc:
            raise ManifestError(
                f"cannot identify NPU architecture for device {device_id}: {exc}"
            ) from exc
        if arch is not None:
            return arch
    else:
        errors.append(f"device table: {failure}")
    # Container mapping can make every npu-smi query fail (UT job exit 215)
    # while ACL works; the runtime SoC name exported by build.sh still gates.
    soc_version = os.environ.get("ASDSIP_SOC_VERSION", "").strip()
    if soc_version:
        return _classify_chip(soc_version)
    raise ManifestError(
        f"cannot identify exactly one supported NPU chip for device {device_id}"
        + (": " + "; ".join(errors[:4]) if errors else "")
    )


def discover_tests(text: str) -> set[str]:
    tests = set()
    suite = None
    for line in text.splitlines():
        if line and not line[0].isspace() and line.rstrip().endswith("."):
            # 值参数化套件头形如 "Generalized/TestX."（尾随点属于套件名）
            suite = line.split()[0]
        elif suite and line.startswith("  "):
            tests.add(suite + line.strip().split()[0])
    return tests


def _read_st_xml(
    path: Path, expected: list[str]
) -> tuple[ET.Element, list[tuple[ET.Element, ET.Element]]]:
    """Match a complete XML execution set, retaining elements for per-case artifacts."""
    if not path.is_file():
        raise ManifestError(f"missing GTest XML result: {path}")
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ManifestError(f"invalid GTest XML result {path}: {exc}") from exc
    records: dict[str, list[tuple[ET.Element, ET.Element]]] = {}
    for name in expected:
        records[name] = []
    unexpected: set[str] = set()
    for suite in root.iter("testsuite"):
        for case in suite.iter("testcase"):
            name = f"{suite.get('name')}.{case.get('name')}"
            if name in records:
                records[name].append((suite, case))
            else:
                unexpected.add(name)
    for name in expected:
        if len(records[name]) != 1:
            raise ManifestError(
                f"expected exactly one execution of {name}, found {len(records[name])}"
            )
    if unexpected:
        raise ManifestError(f"unexpected GTest execution records: {sorted(unexpected)}")
    return root, [records[name][0] for name in expected]


def _case_result(test_name: str, case: ET.Element) -> dict:
    failures = []
    for item in case:
        if item.tag in {"failure", "error", "skipped", "notrun"}:
            failures.append(item)
    reasons = [item.get("message", item.tag) for item in failures]
    # Real GTest XML records disabled/not-run cases as testcase attributes,
    # rather than a <notrun> child element.
    if case.get("status", "run") != "run":
        reasons.append(f"testcase status is {case.get('status')}")
    if case.get("result", "completed") != "completed":
        reasons.append(f"testcase result is {case.get('result')}")
    return {
        "test": test_name,
        "time": float(case.get("time", "0")),
        "status": "failed" if reasons else "passed",
        "reason": "; ".join(reasons),
    }


def read_executed_tests(path: Path, expected: list[str]) -> list[dict]:
    """Require exactly the requested execution set and no implicit pass records."""
    _, records = _read_st_xml(path, expected)
    return [
        _case_result(test_name, case) for test_name, (_, case) in zip(expected, records)
    ]


def read_executed_test(path: Path, expected: str) -> dict:
    """A successful process status is insufficient without an executed test record."""
    return read_executed_tests(path, [expected])[0]


def _new_st_payload(plan) -> dict:
    return {
        "schema_version": 1,
        "mode": plan.payload()["mode"],
        "reasons": list(plan.reasons),
        "selected_operators": list(plan.operators),
        "expected": [],
        "results": [],
        "architecture_skips": [],
    }


def _report_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def _resolve_device_id(args: argparse.Namespace) -> int:
    if args.device_id is not None:
        return args.device_id
    try:
        return int(os.environ.get("ASDSIP_DEVICE_ID", "0"))
    except ValueError as exc:
        raise ManifestError("ASDSIP_DEVICE_ID must be an integer") from exc


def _st_test_names(operator: dict) -> list[str]:
    """Read the declared precision cases: the st_tests list supersedes st_test."""
    tests = operator.get("st_tests")
    if tests is not None:
        if not isinstance(tests, list) or not tests:
            raise ManifestError("st_tests must be a non-empty list of test names")
        return list(tests)
    legacy = operator.get("st_test")
    if not legacy:
        raise ManifestError("operator must declare st_tests (or legacy st_test)")
    return [legacy]


def _plan_st_runnable(plan, manifest: dict, arch: str, payload: dict) -> list[str]:
    ut_arch_cases = manifest.get("ut_arch_cases", {})
    runnable: list[str] = []
    for name in plan.operators:
        operator = manifest["operators"][name]
        required = operator.get("requires_arch", manifest["default_requires_arch"])
        test_names = _st_test_names(operator)
        if arch in required:
            runnable.append(name)
            # 用例级架构门控(ut_arch_cases): 声明了专属架构的用例在其它架构上
            # 转为显式 architecture_skips, 不进入 gtest 批(避免 GTest SKIP 被
            # XML 门禁记为 failed)
            for test_name in test_names:
                case_required = ut_arch_cases.get(test_name)
                if case_required is None:
                    payload["expected"].append(test_name)
                    continue
                required_archs = (
                    [case_required] if isinstance(case_required, str) else case_required
                )
                if arch in required_archs:
                    payload["expected"].append(test_name)
                else:
                    payload["architecture_skips"].append(
                        {
                            "test": test_name,
                            "status": "skipped",
                            "reason": f"requires {required_archs}, current architecture is {arch}",
                            "executed": False,
                        }
                    )
        else:
            for test_name in test_names:
                payload["architecture_skips"].append(
                    {
                        "test": test_name,
                        "status": "skipped",
                        "reason": f"requires {required}, current architecture is {arch}",
                        "executed": False,
                    }
                )
    return runnable


def _write_architecture_skip_report(payload: dict, report_path: Path, arch: str) -> int:
    payload["status"] = "passed"
    payload["executed"] = 0
    payload["wall_time"] = 0.0
    payload["summary"] = {"architecture_skipped": len(payload["architecture_skips"])}
    report_path.write_text(_report_json(payload), encoding="utf-8")
    print(
        f"ST: {len(payload['architecture_skips'])} cases skipped explicitly on {arch}; no executable precision cases"
    )
    return 0


def _st_environment(root: Path, device_id: int | None) -> dict:
    environment = dict(os.environ)
    environment["CURRENT_DIR"] = str(root)
    environment["ASDSIP_UT_KEEP_DEVICE"] = "1"
    # CANN 9.3 is the supported ISTFT environment; skips still fail in XML.
    environment["ASDSIP_ISTFT_UT_ENABLE"] = "1"
    if device_id is not None:
        environment["ASDSIP_DEVICE_ID"] = str(device_id)
    library_path = str(root / "output" / "lib")
    environment["LD_LIBRARY_PATH"] = (
        library_path + os.pathsep + environment.get("LD_LIBRARY_PATH", "")
    )
    return environment


def _verify_st_selection(
    binary: Path, environment: dict, expected: list[str], timeout: float
) -> None:
    try:
        listed = subprocess.run(
            [str(binary), "--gtest_list_tests"],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ManifestError(f"cannot list tests: {exc}") from exc
    available = discover_tests(listed.stdout)
    missing = sorted(set(expected) - available)
    if missing:
        raise ManifestError(f"declared tests are not compiled: {missing}")
    if not expected:
        raise ManifestError("empty precision case selection")


def _run_single_st_case(
    root: Path,
    binary: Path,
    environment: dict,
    test_name: str,
    artifact_dir: Path,
    timeout: float,
) -> dict:
    xml = artifact_dir / "result.xml"
    xml.unlink(missing_ok=True)
    command = [
        str(binary),
        f"--gtest_filter={test_name}",
        f"--gtest_output=xml:{xml}",
    ]
    case_started = time.monotonic()
    completed = None
    try:
        completed = subprocess.run(
            command,
            cwd=root / "build",
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        (artifact_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
        (artifact_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
        result = read_executed_test(xml, test_name)
        if completed.returncode != 0:
            result["status"] = "failed"
            result["reason"] = (
                result["reason"] or f"process exited {completed.returncode}"
            )
        result["returncode"] = completed.returncode
    except (OSError, subprocess.SubprocessError, ManifestError) as exc:
        if completed is not None:
            (artifact_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
            (artifact_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
        result = {
            "test": test_name,
            "status": "failed",
            "reason": str(exc),
            "returncode": None,
        }
    result["wall_time"] = round(time.monotonic() - case_started, 3)
    result["artifacts"] = (
        str(artifact_dir.relative_to(root))
        if artifact_dir.is_relative_to(root)
        else str(artifact_dir)
    )
    return result


def _write_process_logs(artifact_dir: Path, stdout: str, stderr: str) -> None:
    (artifact_dir / "stdout.log").write_text(stdout, encoding="utf-8")
    (artifact_dir / "stderr.log").write_text(stderr, encoding="utf-8")


def _artifact_reference(root: Path, artifact_dir: Path) -> str:
    return (
        str(artifact_dir.relative_to(root))
        if artifact_dir.is_relative_to(root)
        else str(artifact_dir)
    )


def _run_st_batch(
    root: Path,
    binary: Path,
    environment: dict,
    expected: list[str],
    log_root: Path,
    timeout: float,
) -> list[dict]:
    """Run one device process, then split a fully reconciled XML into case artifacts."""
    shutil.rmtree(log_root, ignore_errors=True)
    log_root.mkdir(parents=True, exist_ok=True)
    artifact_dirs = [
        log_root / f"{index:03d}_{name.replace('.', '_')}"
        for index, name in enumerate(expected)
    ]
    for artifact_dir in artifact_dirs:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / "result.xml").unlink(missing_ok=True)
    batch_xml = log_root / "batch_result.xml"
    batch_xml.unlink(missing_ok=True)
    command = [
        str(binary),
        f"--gtest_filter={':'.join(expected)}",
        f"--gtest_output=xml:{batch_xml}",
    ]
    started = time.monotonic()
    completed = None
    stdout = ""
    stderr = ""
    returncode = None
    failure_reason = ""
    records = []
    try:
        completed = subprocess.run(
            command,
            cwd=root / "build",
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = completed.stdout
        stderr = completed.stderr
        returncode = completed.returncode
        _, records = _read_st_xml(batch_xml, expected)
        if returncode != 0:
            failure_reason = f"process exited {returncode}"
    except (OSError, subprocess.SubprocessError, ManifestError) as exc:
        if completed is not None:
            stdout = completed.stdout
            stderr = completed.stderr
            returncode = completed.returncode
        failure_reason = str(exc)
        records = []
    elapsed = round(time.monotonic() - started, 3)
    (log_root / "batch_stdout.log").write_text(stdout, encoding="utf-8")
    (log_root / "batch_stderr.log").write_text(stderr, encoding="utf-8")
    results = []
    for index, (test_name, artifact_dir) in enumerate(zip(expected, artifact_dirs)):
        _write_process_logs(artifact_dir, stdout, stderr)
        result = {
            "test": test_name,
            "status": "failed",
            "reason": failure_reason,
            "returncode": returncode,
            "wall_time": elapsed,
            "artifacts": _artifact_reference(root, artifact_dir),
        }
        if records:
            _, case = records[index]
            result.update(_case_result(test_name, case))
            # Keep the established `time` field; batch mode has no separate
            # per-case process wall clock, so wall_time aliases GTest case time.
            result["wall_time"] = result["time"]
            case_root = ET.Element("testsuites", {"tests": "1"})
            case_suite = ET.SubElement(
                case_root,
                "testsuite",
                {"name": test_name.rsplit(".", 1)[0], "tests": "1"},
            )
            case_suite.append(case)
            ET.ElementTree(case_root).write(
                artifact_dir / "result.xml", encoding="utf-8", xml_declaration=True
            )
            if failure_reason and result["status"] == "passed":
                result["status"] = "failed"
                result["reason"] = failure_reason
        else:
            result["time"] = 0.0
        results.append(result)
    (log_root / "batch_metadata.json").write_text(
        json.dumps({"process_count": 1, "process_wall_time": elapsed}, indent=2) + "\n",
        encoding="utf-8",
    )
    return results


def _finalize_st_report(
    payload: dict, report_path: Path, expected: list[str], overall: str, started: float
) -> int:
    payload["status"] = overall
    payload["executed"] = len(payload["results"])
    payload["wall_time"] = round(time.monotonic() - started, 3)
    payload["summary"] = dict(Counter(item["status"] for item in payload["results"]))
    payload["summary"]["architecture_skipped"] = len(payload["architecture_skips"])
    report_path.write_text(_report_json(payload), encoding="utf-8")
    print(f"ST report: {report_path}; {json.dumps(payload['summary'])}")
    if payload["executed"] != len(expected):
        print("ST error: not every selected precision case executed", file=sys.stderr)
        return 1
    return 0 if overall == "passed" else 1


def _write_documents_skip_report(payload: dict, report_path: Path) -> int:
    payload["status"] = "skipped"
    payload["summary"] = {"architecture_skipped": 0}
    report_path.write_text(_report_json(payload), encoding="utf-8")
    print("ST: documentation-only change; device tests skipped explicitly")
    return 0


def run_st(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    manifest = load_manifest(root=root)
    text = (
        args.file_list.read_text(encoding="utf-8")
        if args.file_list and args.file_list.is_file()
        else None
    )
    plan = select_changes(text, manifest)
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _new_st_payload(plan)
    if plan.skip_device_tests:
        return _write_documents_skip_report(payload, report_path)
    device_id = _resolve_device_id(args)
    arch = args.arch or detect_arch(device_id)
    runnable = _plan_st_runnable(plan, manifest, arch, payload)
    payload["architecture"] = arch
    payload["runnable_operators"] = runnable
    if not payload["expected"]:
        return _write_architecture_skip_report(payload, report_path, arch)
    binary = Path(args.binary).resolve()
    if not binary.is_file():
        print(f"ST error: test executable not found: {binary}", file=sys.stderr)
        return 2
    environment = _st_environment(root, args.device_id)
    _verify_st_selection(binary, environment, payload["expected"], args.timeout)
    expected = payload["expected"]
    if len(set(expected)) != len(expected):
        raise ManifestError("duplicate precision case selections are forbidden")
    overall = "passed"
    started = time.monotonic()
    log_root = report_path.parent / "st_logs"
    payload["execution_mode"] = "isolated" if args.fail_fast else "batch"
    payload["process_count"] = 0
    if args.fail_fast:
        shutil.rmtree(log_root, ignore_errors=True)
        log_root.mkdir(parents=True, exist_ok=True)
        for index, test_name in enumerate(expected):
            artifact_dir = log_root / f"{index:03d}_{test_name.replace('.', '_')}"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            print(f"ST [{index + 1}/{len(expected)}] {test_name}", flush=True)
            result = _run_single_st_case(
                root, binary, environment, test_name, artifact_dir, args.timeout
            )
            payload["results"].append(result)
            payload["process_count"] += 1
            overall = "failed" if result["status"] != "passed" else overall
            print(
                f"ST {result['status'].upper()}: {test_name} ({result['reason']})",
                flush=True,
            )
            if overall == "failed":
                break
    else:
        # 泛化扩到每算子 20 条后批量集达千级, 逐例满额超时会把上限放大到小时级;
        # 改为基础 5 分钟 + 每例 30 秒增量, 兼容大规模用例同时保留真实卡死拦截
        batch_timeout = 300.0 + 30.0 * len(expected)
        print(
            f"ST batch: {len(expected)} cases in one process "
            f"(timeout {batch_timeout:g}s)",
            flush=True,
        )
        payload["process_count"] = 1
        payload["results"] = _run_st_batch(
            root,
            binary,
            environment,
            expected,
            log_root,
            batch_timeout,
        )
        overall = (
            "passed"
            if all(result["status"] == "passed" for result in payload["results"])
            else "failed"
        )
        for result in payload["results"]:
            print(
                f"ST {result['status'].upper()}: {result['test']} ({result['reason']})",
                flush=True,
            )
    return _finalize_st_report(payload, report_path, expected, overall, started)


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=root / "output/bin/ops_st_test")
    parser.add_argument("--file-list", type=Path, default=root / "pr_filelist.txt")
    parser.add_argument("--report", type=Path, default=root / "output/st_result.json")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--device-id", type=int)
    parser.add_argument(
        "--arch",
        choices=ARCHITECTURE_NAMES,
        help="explicit execution architecture; auto-detect by default",
    )
    parser.add_argument("--root", type=Path, default=root, help=argparse.SUPPRESS)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        return run_st(args)
    except (ManifestError, OSError) as exc:
        print(f"ST error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
