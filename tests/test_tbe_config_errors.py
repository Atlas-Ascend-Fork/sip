#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import configparser
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_script_module(name, script_path):
    spec = importlib.util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
_build_util = _load_script_module("build_util", _SCRIPTS_DIR / "build_util.py")
if not hasattr(_build_util, "get_build_target_list"):
    raise ImportError("scripts/build_util.py missing get_build_target_list")
tactics = _load_script_module(
    "update_tbe_tactic_json", _SCRIPTS_DIR / "update_tbe_tactic_json.py"
)


class TacticConfigTest(unittest.TestCase):
    def test_invalid_records_prevent_index_write(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(tactics, "get_code_root", return_value=root),
            patch.object(tactics, "get_tbe_kernel_path", return_value=(root, True)),
            patch.object(tactics, "get_build_target_list", return_value=["ascend910b"]),
        ):
            for record in (
                {"ops": "op"},
                {"ops": "op", "operationName": "Op", "inputCount": "bad"},
            ):
                with self.subTest(record=record):
                    config = configparser.RawConfigParser()
                    config.read_dict({"broken": record})
                    _, ok = tactics.get_tbe_tactic_json(config)
                    self.assertFalse(ok)
            _, ok = tactics.get_tbe_tactic_json(configparser.RawConfigParser())
            self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
