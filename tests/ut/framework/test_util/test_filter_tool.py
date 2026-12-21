#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for tests/ut/framework/test_util/FilterTool.py macro filtering."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

TOOL_PATH = Path(__file__).with_name("FilterTool.py")
SPEC = importlib.util.spec_from_file_location("sip_filter_tool", TOOL_PATH)
FILTER_TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FILTER_TOOL)


class FilterToolMacroTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_find_all_macros_extracts_identifier_without_body_or_truncation(self):
        bf = FILTER_TOOL.BranchFilter(0)
        bf.FindAllMacros(
            [
                "#define CHECK_OK(x) if (!(x)) return -1\n",
                "  #  define MAX_ITEMS 64",
                "#define   \n",
                "int normal_code = 1;\n",
            ]
        )
        self.assertEqual(bf.macroList, ["CHECK_OK", "MAX_ITEMS"])

    def test_filter_scans_source_dir_for_macros_and_matches_branch(self):
        src_dir = self.root / "src"
        src_dir.mkdir()
        header = src_dir / "macros.h"
        header.write_text("#define CHECK_OK(x) if (!(x)) return -1\n", encoding="utf-8")

        cpp_file = src_dir / "demo.cpp"
        cpp_file.write_text(
            "int run(int v) {\n"
            "    CHECK_OK(v);\n"
            "    if (v > 0) return 1;\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )

        in_info = self.root / "in.info"
        out_info = self.root / "out.info"
        in_info.write_text(
            f"SF:{cpp_file}\nBRDA:2,0,0,1\nBRDA:2,0,1,0\nBRDA:3,1,0,1\nend_of_record\n",
            encoding="utf-8",
        )

        bf = FILTER_TOOL.BranchFilter(0)
        bf.Filter(str(in_info), str(out_info), str(src_dir))

        self.assertIn("CHECK_OK", bf.macroList)
        result = out_info.read_text(encoding="utf-8")
        self.assertIn("BRDA:2,0,0,1\n", result)
        self.assertIn("BRDA:2,0,1,0\n", result)
        self.assertNotIn("BRDA:3,1,0,1\n", result)

    def test_filter_skips_record_of_missing_source_file_and_completes(self):
        src_dir = self.root / "src"
        src_dir.mkdir()
        header = src_dir / "macros.h"
        header.write_text("#define CHECK_OK(x) if (!(x)) return -1\n", encoding="utf-8")

        cpp_file = src_dir / "demo.cpp"
        cpp_file.write_text(
            "int run(int v) {\n    CHECK_OK(v);\n    return 0;\n}\n",
            encoding="utf-8",
        )

        in_info = self.root / "in.info"
        out_info = self.root / "out.info"
        in_info.write_text(
            f"SF:{cpp_file}\nBRDA:2,0,0,1\nend_of_record\n"
            f"SF:{self.root / 'deleted.cpp'}\nBRDA:1,0,0,1\nend_of_record\n",
            encoding="utf-8",
        )

        bf = FILTER_TOOL.BranchFilter(0)
        bf.Filter(str(in_info), str(out_info), str(src_dir))

        result = out_info.read_text(encoding="utf-8")
        self.assertIn("BRDA:2,0,0,1\n", result)
        self.assertNotIn("deleted.cpp", result)
        self.assertNotIn("BRDA:1,0,0,1\n", result)

    def test_filter_tolerates_brda_line_number_beyond_current_file(self):
        src_dir = self.root / "src"
        src_dir.mkdir()
        header = src_dir / "macros.h"
        header.write_text("#define CHECK_OK(x) if (!(x)) return -1\n", encoding="utf-8")

        cpp_file = src_dir / "short.cpp"
        cpp_file.write_text(
            "int run(int v) {\n    return 0;\n}\n",
            encoding="utf-8",
        )

        in_info = self.root / "in.info"
        out_info = self.root / "out.info"
        in_info.write_text(
            f"SF:{cpp_file}\nBRDA:99,0,0,1\nBRDA:2,0,0,1\nend_of_record\n",
            encoding="utf-8",
        )

        bf = FILTER_TOOL.BranchFilter(0)
        bf.Filter(str(in_info), str(out_info), str(src_dir))

        result = out_info.read_text(encoding="utf-8")
        self.assertIn(f"SF:{cpp_file}\n", result)
        self.assertNotIn("BRDA:99,0,0,1\n", result)
        self.assertNotIn("BRDA:2,0,0,1\n", result)


if __name__ == "__main__":
    unittest.main()
