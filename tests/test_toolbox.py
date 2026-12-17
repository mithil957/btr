"""Tests for CLI-native `toolbox` discovery registry."""
from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path

from btr.toolbox import discover_tools, search_tools, show_tool, tool_bin_dirs


class TestToolbox(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "btr_home"
        self.user_tools = self.home / "tools"
        custom_dir = self.user_tools / "hello_tool"
        custom_dir.mkdir(parents=True)
        (custom_dir / "TOOL.md").write_text(
            "---\n"
            "name: hello_tool\n"
            "description: Say hello from a custom local tool.\n"
            "tags: [demo, greeting]\n"
            "---\n\n"
            "Run `hello_tool --name world` to print a greeting.\n",
            encoding="utf-8",
        )
        exe = custom_dir / "hello_tool"
        exe.write_text("#!/bin/sh\necho hello\n", encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_discovers_builtin_and_user_tools(self) -> None:
        tools = discover_tools(home=self.home)
        names = {t.name for t in tools}
        self.assertTrue({"mem", "toolbox", "hello_tool"}.issubset(names))

    def test_search_and_show(self) -> None:
        hits = search_tools("greeting", home=self.home)
        self.assertEqual([h["tool"].name for h in hits], ["hello_tool"])

        mem_entry = show_tool("mem", home=self.home)
        self.assertIsNotNone(mem_entry)
        assert mem_entry is not None
        self.assertIn("mem describe", mem_entry.body)
        self.assertTrue(os.access(mem_entry.executable, os.X_OK))

    def test_override_precedence_and_bin_dirs(self) -> None:
        # User tool with same name as builtin overrides builtin
        override_dir = self.user_tools / "mem"
        override_dir.mkdir(parents=True)
        (override_dir / "TOOL.md").write_text(
            "---\nname: mem\ndescription: Custom overridden mem.\n---\nCustom body\n",
            encoding="utf-8",
        )
        exe = override_dir / "mem"
        exe.write_text("#!/bin/sh\necho custom-mem\n", encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

        mem_entry = show_tool("mem", home=self.home)
        assert mem_entry is not None
        self.assertEqual(mem_entry.description, "Custom overridden mem.")
        self.assertIn(override_dir.resolve(), tool_bin_dirs(home=self.home))


if __name__ == "__main__":
    unittest.main()
