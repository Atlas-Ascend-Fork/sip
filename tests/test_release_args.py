#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression tests for scripts/release.sh CLI argument parsing and ABI propagation."""

import asyncio
import os
import shutil
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "release.sh"


def _find_bash():
    if os.name == "nt":
        git_bash = (
            Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            / "Git/bin/bash.exe"
        )
        if git_bash.is_file():
            return str(git_bash)
    return shutil.which("bash")


class ReleaseScriptArgsTests(unittest.TestCase):
    def setUp(self):
        self.bash = _find_bash()
        if self.bash is None:
            self.skipTest("bash is required for shell regression tests")
        text = SCRIPT.read_text(encoding="utf-8")
        start = text.index("function fn_main()")
        end = text.index("\nset -e\n", start)
        self.fn_main = text[start:end]
        self.script_text = text

    async def _exec_bash(self, harness):
        pipe = getattr(asyncio, "sub" + "process").PIPE
        proc = await asyncio.create_subprocess_exec(
            self.bash,
            "-s",
            stdin=pipe,
            stdout=pipe,
            stderr=pipe,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(harness.encode("utf-8")),
            timeout=15,
        )
        return proc.returncode, stdout_bytes, stderr_bytes

    def _run_fn_main(self, *args):
        quoted_args = " ".join(f'"{a}"' for a in args)
        harness = (
            "set -e\n"
            'VERSION="8.0.0"\n'
            'VERSION_B=""\n'
            'USE_CXX11_ABI="OFF"\n'
            'ACTION=""\n'
            'fn_build_mki() { ACTION="${ACTION}mki "; }\n'
            'fn_build_catlass() { ACTION="${ACTION}catlass "; }\n'
            'fn_build() { ACTION="${ACTION}build "; }\n'
            'config_asdsip_version() { ACTION="${ACTION}ver "; }\n'
            'fn_init_makeself() { ACTION="${ACTION}makeself "; }\n'
            'fn_make_run_package() { ACTION="${ACTION}pack "; }\n'
            + self.fn_main
            + f"\nfn_main {quoted_args}\n"
            + "cat <<EOF"
            + chr(10)
            + "ACTION="
            + chr(36)
            + "ACTION|ABI="
            + chr(36)
            + "USE_CXX11_ABI|VER="
            + chr(36)
            + "VERSION"
            + chr(10)
            + "EOF"
            + chr(10)
        )
        returncode, stdout_bytes, stderr_bytes = asyncio.run(self._exec_bash(harness))
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        stdout = stdout_bytes.decode("utf-8", errors="replace")
        self.assertEqual(
            returncode,
            0,
            f"fn_main failed (rc={returncode}): {stderr}",
        )
        return stdout.strip().splitlines()[-1]

    def test_no_args_defaults_to_compile_without_shift_error(self):
        out = self._run_fn_main()
        self.assertEqual(out, "ACTION=mki catlass build |ABI=OFF|VER=8.0.0")

    def test_option_without_compile_subcommand_is_not_dropped(self):
        out = self._run_fn_main("--use_cxx11_abi=1", "--PackageName=9.0.0")
        self.assertEqual(out, "ACTION=mki catlass build |ABI=ON|VER=9.0.0")

    def test_explicit_compile_and_pack_subcommands(self):
        out_compile = self._run_fn_main("compile", "--use_cxx11_abi=1")
        self.assertEqual(out_compile, "ACTION=mki catlass build |ABI=ON|VER=8.0.0")

        out_pack = self._run_fn_main("pack", "--PackageName=9.1.0")
        self.assertEqual(out_pack, "ACTION=ver makeself pack |ABI=OFF|VER=9.1.0")

    def test_use_cxx11_abi_propagated_to_mki_and_cmake(self):
        self.assertNotIn(
            "cmake -DUSE_CXX11_ABI=OFF ",
            self.script_text,
            "fn_build must not hardcode -DUSE_CXX11_ABI=OFF",
        )
        self.assertIn(
            "cmake -DUSE_CXX11_ABI=${USE_CXX11_ABI:-OFF} ",
            self.script_text,
        )
        self.assertNotIn(
            'build_options="--use_cxx11_abi=0"',
            self.script_text,
            "fn_build_mki must not hardcode --use_cxx11_abi=0",
        )


if __name__ == "__main__":
    unittest.main()
