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


def xml(*tests, test="Suite.Basic", status="passed"):
    records = []
    for item in tests or ((test, status),):
        test_name, case_status = (item, "passed") if isinstance(item, str) else item
        detail = (
            "" if case_status == "passed" else f'<{case_status} message="bad value"/>'
        )
        suite, name = test_name.rsplit(".", 1)
        records.append(
            f'<testsuite name="{suite}" tests="1"><testcase name="{name}" time="0.25">{detail}</testcase></testsuite>'
        )
    return f'<?xml version="1.0"?><testsuites tests="{len(records)}">{"".join(records)}</testsuites>'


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


def test_typed_suite_after_plain_suite():
    listing = "Plain.\n  Basic\nTyped/0.  # TypeParam = int\n  \n  Vector\n"
    assert RUNNER.discover_tests(listing) == {"Plain.Basic", "Typed/0.Vector"}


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


def test_case_level_arch_gate_skips_instead_of_gtest_skip(tmp_path):
    # ut_arch_cases 声明的用例级架构门控(如 arch35 专属 kaiser 回归)在 arch22 上
    # 必须转为显式 architecture_skips 并从 gtest 批中剔除, 而不是让 GTest SKIP
    # 被 XML 门禁记为 failed
    plan = type(
        "Plan",
        (),
        {
            "operators": ("kaiser_window",),
            "reasons": (),
            "skip_device_tests": False,
            "payload": lambda self: {"mode": "full"},
        },
    )()
    payload = RUNNER._new_st_payload(plan)
    manifest = RUNNER.load_manifest(root=ROOT)
    manifest["operators"]["kaiser_window"]["requires_arch"] = ["arch22"]
    runnable = RUNNER._plan_st_runnable(plan, manifest, "arch22", payload)
    assert runnable == ["kaiser_window"]
    # arch22: arch35 专属用例被剔除出 gtest 批, 其余保留
    assert (
        "TestKaiserWindowValues.LargeBetaResolvesCenterNeighbors"
        not in payload["expected"]
    )
    assert "TestKaiserWindowValues.PeriodicBeta12" in payload["expected"]
    assert "Generalized/TestKaiserWindowValues.Sweep/0" in payload["expected"]
    skips22 = [item["test"] for item in payload["architecture_skips"]]
    assert "TestKaiserWindowValues.LargeBetaResolvesCenterNeighbors" in skips22

    # 算子级放行 + 用例级放行(arch35 机器上 arch35 专属用例保留执行)
    payload35 = RUNNER._new_st_payload(plan)
    manifest35 = RUNNER.load_manifest(root=ROOT)
    manifest35["operators"]["kaiser_window"]["requires_arch"] = ["arch22", "arch35"]
    runnable35 = RUNNER._plan_st_runnable(plan, manifest35, "arch35", payload35)
    assert runnable35 == ["kaiser_window"]
    assert (
        "TestKaiserWindowValues.LargeBetaResolvesCenterNeighbors"
        in payload35["expected"]
    )
    assert "TestKaiserWindowValues.PeriodicBeta12" in payload35["expected"]
    assert payload35["architecture_skips"] == []


def test_batch_st_uses_one_process_and_splits_case_artifacts(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "build").mkdir(parents=True)
    binary = root / "output/bin/ops_st_test"
    binary.parent.mkdir(parents=True)
    binary.touch()
    expected = ["Suite.Basic", "Other.Golden"]
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        xml_path = Path(command[-1].split(":", 1)[1])
        xml_path.write_text(xml("Suite.Basic", "Other.Golden"), encoding="utf-8")
        return type(
            "Completed", (), {"stdout": "both tests", "stderr": "", "returncode": 0}
        )()

    monkeypatch.setattr(RUNNER.subprocess, "run", fake_run)
    results = RUNNER._run_st_batch(root, binary, {}, expected, root / "logs", 20)
    assert len(calls) == 1
    assert calls[0][1] == f"--gtest_filter={':'.join(expected)}"
    assert [result["status"] for result in results] == ["passed", "passed"]
    for index, test_name in enumerate(expected):
        case_dir = root / "logs" / f"{index:03d}_{test_name.replace('.', '_')}"
        assert (
            RUNNER.read_executed_test(case_dir / "result.xml", test_name)["status"]
            == "passed"
        )
        assert (case_dir / "stdout.log").read_text(encoding="utf-8") == "both tests"
    assert [result["time"] for result in results] == [0.25, 0.25]
    assert [result["wall_time"] for result in results] == [0.25, 0.25]
    assert (root / "logs/batch_metadata.json").is_file()


def test_batch_st_removes_stale_case_artifacts(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "build").mkdir(parents=True)
    binary = root / "binary"
    binary.touch()
    stale = root / "logs/stale.xml"
    stale.parent.mkdir(parents=True)
    stale.write_text(xml(status="failure"), encoding="utf-8")

    def fake_run(command, **kwargs):
        Path(command[-1].split(":", 1)[1]).write_text(xml(), encoding="utf-8")
        return type("Completed", (), {"stdout": "", "stderr": "", "returncode": 0})()

    monkeypatch.setattr(RUNNER.subprocess, "run", fake_run)
    result = RUNNER._run_st_batch(root, binary, {}, ["Suite.Basic"], root / "logs", 20)[
        0
    ]
    assert result["status"] == "passed"
    assert not stale.exists()


@pytest.mark.parametrize(
    "replacement, match",
    (
        (xml("Other.Golden"), "found 0"),
        (xml("Suite.Basic", "Unexpected.Record"), "unexpected GTest execution records"),
    ),
)
def test_batch_st_rejects_missing_and_extra_records(
    tmp_path, monkeypatch, replacement, match
):
    root = tmp_path / "repo"
    (root / "build").mkdir(parents=True)
    binary = root / "binary"
    binary.touch()

    def fake_run(command, **kwargs):
        Path(command[-1].split(":", 1)[1]).write_text(replacement, encoding="utf-8")
        return type("Completed", (), {"stdout": "", "stderr": "", "returncode": 0})()

    monkeypatch.setattr(RUNNER.subprocess, "run", fake_run)
    results = RUNNER._run_st_batch(root, binary, {}, ["Suite.Basic"], root / "logs", 20)
    assert len(results) == 1
    assert results[0]["status"] == "failed"
    assert match in results[0]["reason"]


@pytest.mark.parametrize(
    "attributes, match",
    (
        ('status="notrun" result="suppressed"', "testcase status is notrun"),
        ('status="run" result="skipped"', "testcase result is skipped"),
    ),
)
def test_executed_test_rejects_gtest_notrun_attributes(tmp_path, attributes, match):
    """GTest emits not-run/suppressed states as testcase attributes, not children."""
    result = tmp_path / "result.xml"
    result.write_text(
        '<?xml version="1.0"?><testsuites tests="1"><testsuite name="Suite" tests="1">'
        f'<testcase name="Basic" time="0" {attributes}/>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    case_result = RUNNER.read_executed_test(result, "Suite.Basic")
    assert case_result["status"] == "failed"
    assert match in case_result["reason"]


def test_batch_st_rejects_duplicate_skip_notrun_and_process_failure(
    tmp_path, monkeypatch
):
    root = tmp_path / "repo"
    (root / "build").mkdir(parents=True)
    binary = root / "binary"
    binary.touch()
    duplicate = xml("Suite.Basic", "Suite.Basic")
    for text, returncode, match in (
        (duplicate, 0, "found 2"),
        (xml(status="notrun"), 0, "bad value"),
        (xml(status="skipped"), 0, "bad value"),
        (xml(), 1, "process exited 1"),
    ):

        def fake_run(command, _text=text, _returncode=returncode, **kwargs):
            Path(command[-1].split(":", 1)[1]).write_text(_text, encoding="utf-8")
            return type(
                "Completed", (), {"stdout": "", "stderr": "", "returncode": _returncode}
            )()

        monkeypatch.setattr(RUNNER.subprocess, "run", fake_run)
        result = RUNNER._run_st_batch(
            root, binary, {}, ["Suite.Basic"], root / "logs", 20
        )[0]
        assert result["status"] == "failed"
        assert match in result["reason"]


def test_fail_fast_keeps_isolated_first_failure_semantics(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "build").mkdir(parents=True)
    binary = root / "binary"
    binary.touch()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        Path(command[-1].split(":", 1)[1]).write_text(
            xml(status="failure"), encoding="utf-8"
        )
        return type("Completed", (), {"stdout": "", "stderr": "", "returncode": 1})()

    monkeypatch.setattr(RUNNER.subprocess, "run", fake_run)
    args = type(
        "Args",
        (),
        {"root": root, "binary": binary, "report": root / "report.json", "timeout": 10},
    )()
    monkeypatch.setattr(RUNNER, "load_manifest", lambda root: {"unused": True})
    monkeypatch.setattr(
        RUNNER,
        "select_changes",
        lambda text, manifest: type(
            "Plan",
            (),
            {
                "operators": ("a", "b"),
                "reasons": (),
                "skip_device_tests": False,
                "payload": lambda self: {"mode": "full"},
            },
        )(),
    )
    monkeypatch.setattr(
        RUNNER,
        "_plan_st_runnable",
        lambda plan, manifest, arch, payload: payload["expected"].extend(
            ["Suite.Basic", "Other.Golden"]
        )
        or ["a", "b"],
    )
    monkeypatch.setattr(RUNNER, "_verify_st_selection", lambda *args: None)
    args.file_list = None
    args.device_id = 0
    args.arch = "arch22"
    args.fail_fast = True
    assert RUNNER.run_st(args) == 1
    assert len(calls) == 1
    payload = json.loads((root / "report.json").read_text(encoding="utf-8"))
    assert payload["execution_mode"] == "isolated"
    assert payload["process_count"] == 1
    assert payload["executed"] == 1


def test_st_environment_omits_trailing_colon_when_ld_library_path_unset(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    env = RUNNER._st_environment(tmp_path, 0)
    assert env["LD_LIBRARY_PATH"] == str(tmp_path / "output" / "lib")


@pytest.mark.parametrize("bad_timeout", ("nan", "inf", "-inf", "0", "-5"))
def test_main_rejects_nonfinite_or_nonpositive_timeout(bad_timeout):
    with pytest.raises(SystemExit) as excinfo:
        RUNNER.main(["--timeout", bad_timeout])
    assert excinfo.value.code == 2
