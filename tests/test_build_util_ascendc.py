#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for scripts/build_util.py AscendC object packaging."""

import configparser
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_BUILD_UTIL_SPEC = importlib.util.spec_from_file_location(
    "build_util", REPO_ROOT / "scripts" / "build_util.py"
)
if _BUILD_UTIL_SPEC is None or _BUILD_UTIL_SPEC.loader is None:
    raise ImportError("Failed to load scripts/build_util.py")
build_util = importlib.util.module_from_spec(_BUILD_UTIL_SPEC)
_BUILD_UTIL_SPEC.loader.exec_module(build_util)


TARGET_VERSION = "ascend910b"

ASCENDC_TACTIC_JSON = {
    "binFileName": "sample_kernel",
    "compileInfo": {"block_dim": 1},
    "opParaSize": 16,
    "coreType": "AiCore",
    "magic": "RT_DEV_BINARY_MAGIC_ELF",
    "kernelList": [{"kernelName": "sample_kernel_0"}],
}


class BuildUtilAscendCCodeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.output_dir = self.cache_dir / "obj" / TARGET_VERSION
        self.output_dir.mkdir(parents=True)
        self.addCleanup(self._tmp.cleanup)

    def _create_ascendc_kernel(self, operation, tactic, stem, payload=b"\x7fELFobj"):
        tactic_dir = self.cache_dir / "op_kernels" / TARGET_VERSION / operation / tactic
        tactic_dir.mkdir(parents=True, exist_ok=True)
        (tactic_dir / f"{stem}.json").write_text(
            json.dumps(ASCENDC_TACTIC_JSON), encoding="utf-8"
        )
        (tactic_dir / f"{stem}.o").write_bytes(payload)

    def test_duplicate_tactic_cannot_replace_metadata(self):
        self._create_ascendc_kernel("fft", "shared", "kernel")
        self._create_ascendc_kernel("blas", "shared", "other")
        with self.assertRaises(SystemExit):
            build_util.copy_ascendc_code(
                {}, str(self.cache_dir), TARGET_VERSION, str(self.output_dir)
            )

    def test_duplicate_object_path_is_rejected(self):
        self._create_ascendc_kernel("fft", "first", "kernel", b"A")
        self._create_ascendc_kernel("fft", "second", "kernel", b"B")
        with self.assertRaises(SystemExit) as error:
            build_util.copy_ascendc_code(
                {}, str(self.cache_dir), TARGET_VERSION, str(self.output_dir)
            )
        self.assertEqual(error.exception.code, 1)

    def test_copy_ascendc_code_uses_object_filename_and_meta_path(self):
        payload = b"\x7fELF_ascendc_binary"
        self._create_ascendc_kernel("fft", "fft_tactic", "fft_kernel", payload)

        meta_info = {}
        count = build_util.copy_ascendc_code(
            meta_info, str(self.cache_dir), TARGET_VERSION, str(self.output_dir)
        )

        self.assertEqual(count, 1)
        expected_obj = self.output_dir / "fft" / "fft_kernel.o"
        wrong_json = self.output_dir / "fft" / "fft_kernel.json"
        self.assertTrue(expected_obj.is_file(), "object file should keep .o suffix")
        self.assertFalse(
            wrong_json.exists(), "object binary must not be copied to .json filename"
        )
        self.assertEqual(expected_obj.read_bytes(), payload)
        self.assertEqual(
            meta_info["fft_tactic"][0], os.path.join("fft", "fft_kernel.o")
        )

    def test_copy_tbe_code_all_version_writes_ascendc_object_in_meta_ini(self):
        self._create_ascendc_kernel("blas", "blas_tactic", "blas_kernel")
        kernel_dir = self.cache_dir / "tbe_kernels"
        kernel_dir.mkdir()
        tbe_ini = configparser.RawConfigParser()
        tbe_ini.optionxform = lambda option: option

        build_util.copy_tbe_code_all_version(
            {
                "env_code_root": str(self.cache_dir),
                "target_version_list": [TARGET_VERSION],
                "env_cache_dir": str(self.cache_dir),
                "tbe_kernel_path": str(kernel_dir),
                "tbe_ini": tbe_ini,
            }
        )

        meta = (self.output_dir / "meta.ini").read_text(encoding="utf-8")
        expected_rel = os.path.join("blas", "blas_kernel.o")
        self.assertIn(f"blas_tactic.Object={expected_rel}\n", meta)
        self.assertNotIn("blas_kernel.json", meta)


if __name__ == "__main__":
    unittest.main()
