# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""The ST runner must account for real execution rather than process success."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "sip_st_runner", ROOT / "tests/st/run_st.py"
)
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


def xml(test="Suite.Basic", status="passed"):
    detail = "" if status == "passed" else f'<{status} message="bad value"/>'
    suite, name = test.rsplit(".", 1)
    return f'<?xml version="1.0"?><testsuites tests="1"><testsuite name="{suite}" tests="1"><testcase name="{name}" time="0.25">{detail}</testcase></testsuite></testsuites>'


def test_soc_detection_is_explicit_and_fail_closed(monkeypatch):
    monkeypatch.delenv("ASDSIP_ARCH", raising=False)
    monkeypatch.delenv("ASDSIP_SOC_VERSION", raising=False)

    class Result:
        stdout = "NPU ID : 0\nChip Name : 910B3\n"

    def runner(*args, **kwargs):
        return Result()

    assert RUNNER.detect_arch(0, runner) == "arch22"
    Result.stdout = "Chip Name : Ascend950PR\n"
    assert RUNNER.detect_arch(0, runner) == "arch35"
    Result.stdout = "Chip Name : UnknownChip\n"
    with pytest.raises(RUNNER.ManifestError, match="unsupported NPU chip name"):
        RUNNER.detect_arch(0, runner)
    Result.stdout = "not a chip report"
    with pytest.raises(RUNNER.ManifestError, match="exactly one supported NPU chip"):
        RUNNER.detect_arch(0, runner)


def test_soc_detection_falls_back_to_container_probes(monkeypatch):
    """CI containers can fail every npu-smi query (UT job exit 215) while the
    ACL device probe works; detection must use the aggregate table and the
    runtime SoC export before failing closed."""
    monkeypatch.delenv("ASDSIP_ARCH", raising=False)
    monkeypatch.delenv("ASDSIP_SOC_VERSION", raising=False)

    def failing_runner(command, **kwargs):
        raise subprocess.CalledProcessError(215, command)

    # The requested id fails but another mapped board answers.
    def other_board_runner(command, **kwargs):
        if (
            command[:5] == ["npu-smi", "info", "-t", "board", "-i"]
            and command[5] != "0"
        ):
            return type("Result", (), {"stdout": "Chip Name : 910B4\n"})()
        raise subprocess.CalledProcessError(215, command)

    assert RUNNER.detect_arch(0, other_board_runner) == "arch22"

    # Only the aggregate device table is available.
    def table_runner(command, **kwargs):
        if command == ["npu-smi", "info"]:
            return type(
                "Result", (), {"stdout": "| 0     910B3               | OK |\n"}
            )()
        raise subprocess.CalledProcessError(215, command)

    assert RUNNER.detect_arch(0, table_runner) == "arch22"

    # Neither works, but build.sh exported the ACL runtime SoC version.
    monkeypatch.setenv("ASDSIP_SOC_VERSION", "Ascend910B")
    assert RUNNER.detect_arch(0, failing_runner) == "arch22"

    # An unsupported runtime SoC name still fails closed.
    monkeypatch.setenv("ASDSIP_SOC_VERSION", "Ascend310P3")
    with pytest.raises(RUNNER.ManifestError, match="unsupported NPU chip name"):
        RUNNER.detect_arch(0, failing_runner)

    # An explicit override is honored and validated.
    monkeypatch.setenv("ASDSIP_ARCH", "arch35")
    assert RUNNER.detect_arch(0, failing_runner) == "arch35"
    monkeypatch.setenv("ASDSIP_ARCH", "arch99")
    with pytest.raises(RUNNER.ManifestError, match="ASDSIP_ARCH must be"):
        RUNNER.detect_arch(0, failing_runner)


def test_exact_gtest_discovery_ignores_comments():
    assert RUNNER.discover_tests(
        "Suite.\n  Basic # comment\n  Other\nNext.\n  Case\n"
    ) == {
        "Suite.Basic",
        "Suite.Other",
        "Next.Case",
    }


def test_executed_test_requires_exact_record_and_rejects_skip(tmp_path):
    result = tmp_path / "result.xml"
    result.write_text(xml(), encoding="utf-8")
    assert RUNNER.read_executed_test(result, "Suite.Basic")["status"] == "passed"
    for text, match in (
        (xml("Suite.Other"), "found 0"),
        (xml(status="skipped"), "failed"),
        ("not xml", "invalid GTest XML"),
    ):
        result.write_text(text, encoding="utf-8")
        if match == "failed":
            assert (
                RUNNER.read_executed_test(result, "Suite.Basic")["status"] == "failed"
            )
        else:
            with pytest.raises(RUNNER.ManifestError, match=match):
                RUNNER.read_executed_test(result, "Suite.Basic")
    result.unlink()
    with pytest.raises(RUNNER.ManifestError, match="missing GTest XML"):
        RUNNER.read_executed_test(result, "Suite.Basic")


def test_document_only_st_writes_explicit_machine_readable_skip(tmp_path):
    changes = tmp_path / "changes.txt"
    changes.write_text("README.md\n", encoding="utf-8")
    report = tmp_path / "report.json"
    args = type(
        "Args",
        (),
        {
            "root": ROOT,
            "file_list": changes,
            "report": report,
            "binary": tmp_path / "absent",
            "timeout": 10,
            "device_id": None,
            "arch": "arch22",
            "fail_fast": False,
        },
    )()
    assert RUNNER.run_st(args) == 0

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["status"] == "skipped"
    assert payload["mode"] == "documents"
    assert payload["results"] == []


def test_only_non_target_arch_cases_are_explicitly_skipped(tmp_path):
    changes = tmp_path / "changes.txt"
    changes.write_text(
        "ops/fft/fftshift/kernel/fftshift.cpp\nops/fft/ifftshift/kernel/ifftshift.cpp\n",
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    args = type(
        "Args",
        (),
        {
            "root": ROOT,
            "file_list": changes,
            "report": report,
            "binary": tmp_path / "absent",
            "timeout": 10,
            "device_id": 0,
            "arch": "arch22",
            "fail_fast": False,
        },
    )()
    assert RUNNER.run_st(args) == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["executed"] == 0
    assert payload["status"] == "passed"
    assert payload["summary"] == {"architecture_skipped": 2}
    assert [item["status"] for item in payload["architecture_skips"]] == [
        "skipped",
        "skipped",
    ]
