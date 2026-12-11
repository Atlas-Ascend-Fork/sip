# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Extend the existing v1.0.6 OAT gate with the ownership check."""

from __future__ import annotations

import os
import re
import sys
import tempfile
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path

from oat import precommit as oat


def _process_id(pid):
    if os.name == "nt":
        import psutil

        try:
            started = int(psutil.Process(pid).create_time() * 1000)
        except psutil.NoSuchProcess as exc:
            raise ProcessLookupError(pid) from exc
        except psutil.AccessDenied as exc:
            raise PermissionError(pid) from exc
        return f"{pid}_{started}"
    if Path("/proc").is_dir():
        # Field 22 is the start time. The process name in parentheses can
        # contain spaces, so split after its closing parenthesis.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return f"{pid}_{fields[19]}"
    os.kill(pid, 0)
    return str(pid)


def _run_id():
    if os.name != "nt":
        return _process_id(os.getppid())

    # Windows venv redirectors have one PID per batch. Use the shared caller.
    import psutil

    caller = psutil.Process().parent()
    if caller is None:
        raise RuntimeError("Cannot identify OAT caller")
    command = caller.cmdline()
    if len(command) > 1 and Path(command[1]).name == Path(__file__).name:
        caller = caller.parent()
    if caller is None:
        raise RuntimeError("Cannot identify OAT caller")
    return _process_id(caller.pid)


@contextmanager
def _lock(path):
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _cleanup_stale_state(results, current):
    """Remove finished runs while preserving other active callers."""
    for path in results.iterdir():
        name = os.path.normcase(path.name)
        if not name.startswith(".sip_oat_") or not name.endswith(".json"):
            continue
        if path == current:
            continue
        try:
            saved = path.stem[len(".sip_oat_") :].split("_", 1)[1]
            active = _process_id(int(saved.split("_", 1)[0])) == saved
        except PermissionError:
            continue
        except (OSError, ValueError, IndexError):
            active = False
        if not active:
            path.unlink()


COPYRIGHT_COUNT = "Copyright Header Invalid Total Count:"


def _validate_xml(path, visited):
    from lxml import etree

    path = path.resolve()
    if path in visited:
        return
    visited.add(path)
    config = etree.parse(str(path)).getroot().find("oatconfig")
    if config is None:
        raise ValueError(f"Missing oatconfig in {path}")
    for item in config.findall("import"):
        name = item.get("file", "").strip()
        if not name:
            raise ValueError(f"Empty import in {path}")
        _validate_xml(path.parent / name, visited)


def _owner_matches(owner, expected):
    def normalize(value):
        value = re.sub(r"^copyright\s*(?:\(c\)|©)?\s*", "", value.strip(), flags=re.I)
        value = re.sub(r"\ball rights reserved\.?\s*$", "", value, flags=re.I)
        if not re.search(r"\d{4}", expected):
            value = re.sub(r"^\d{4}(?:\s*[-–]\s*\d{4})?(?:\s+|[,;]\s*)", "", value)
            value = re.sub(r"\s+\d{4}(?:\s*[-–]\s*\d{4})?[.,;]?\s*$", "", value)
        return " ".join(value.lower().split()).strip(" .,;")

    return (
        expected == "\N{ASTERISK}"
        or bool(normalize(expected))
        and normalize(owner) == normalize(expected)
    )


def _scan(root, files, report_dir):
    from oat.analysis.document import Issue
    from oat.analysis.pipeline import run_pipeline
    from oat.analysis.policy_verifier import _is_filtered, _path_matches
    from oat.config.loader import build_task
    from oat.reporter.plain_reporter import PlainReporter

    xml = oat._resolve_oat_xml(root)
    if xml:
        _validate_xml(xml, set())
    task = build_task(Namespace(s=str(root), r=str(report_dir), n=root.name, w=1))
    # Pass a list directly so commas in filenames cannot split the scan input.
    task.file_list = [str(path) for path in files]
    model = run_pipeline(task)
    project = task.active_project
    for doc in model.documents:
        if not project or not project.policy or doc.file_type != "text":
            continue
        items = [
            item
            for item in project.policy.items_of_type("copyright")
            if _path_matches(doc.rel_path, item.path)
            and not _is_filtered(doc, item, project.file_filter, task.file_filters)
        ]
        doc.issues = [issue for issue in doc.issues if issue.issue_type != "copyright"]
        if items and (
            not doc.copyright_owners
            or any(
                not any(_owner_matches(owner, item.name) for item in items)
                for owner in doc.copyright_owners
            )
        ):
            doc.issues.append(
                Issue("copyright", "Copyright header does not match project policy")
            )
    PlainReporter(task, model).write()
    return (report_dir / f"PlainReport_{root.name}.txt").read_text(encoding="utf-8")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        return 0

    root = oat._repo_root().resolve()
    results = root / "oat_reports"
    try:
        files = oat._collect_files(root, args)
        if len(files) != len(args):
            raise ValueError("OAT input file is missing")
        run_id = f"{oat._head_sha()}_{_run_id()}"
        results.mkdir(exist_ok=True)
        state_file = results / f".sip_oat_{run_id}.json"
        result_file = results / "result.txt"

        # Reuse the original engine, project configuration and plain report.
        with tempfile.TemporaryDirectory(prefix="oat_reports_") as temp:
            report_dir = Path(temp)
            report = _scan(root, files, report_dir)

        section = oat._extract_section(report, COPYRIGHT_COUNT)
        details = oat._extract_issue_details(section)
        if not section or len(details) != oat._parse_count(section, COPYRIGHT_COUNT):
            raise ValueError("Incomplete OAT copyright report")

        # Keep the existing filetype/license aggregation and deduplication.
        with _lock(results / ".sip_oat.lock"):
            _cleanup_stale_state(results, state_file)
            state = oat._load_state(state_file)
            state = oat._merge_batch_into_state(state, files, report)
            state["copyright_details"] = oat._merge_details(
                state.get("copyright_details", []), details
            )
            oat._save_state(state_file, state)
            section_type, section_license, invalid_type, invalid_license = (
                oat._build_sections(state["type_details"], state["lic_details"])
            )
            oat._write_result(
                result_file,
                root.name,
                len(state["checked_files"]),
                section_type,
                section_license,
            )
            invalid_copyright = len(state["copyright_details"])
            with result_file.open("a", encoding="utf-8") as output:
                output.write("\n" + COPYRIGHT_COUNT + f" {invalid_copyright}\n")
                for line in state["copyright_details"]:
                    output.write(line + "\n")

            failed = invalid_type + invalid_license + invalid_copyright
            if failed or oat._verbose():
                print(result_file.read_text(encoding="utf-8"), end="")
            return 1 if failed else 0
    except Exception as exc:
        print(f"[OAT] Scan failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
