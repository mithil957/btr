"""Tests for CLI-native `toolbox` discovery registry and private `~/.btr/bin/` shims."""
from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from btr.shell import build_shell_env
from btr.toolbox import (
    discover_tools,
    ensure_builtin_shims,
    is_valid_tool_name,
    search_tools,
    show_tool,
    tool_bin_dirs,
)
from btr.toolbox import main as toolbox_main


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
        self.assertTrue({"mem", "toolbox", "ctx", "view", "btr", "hello_tool"}.issubset(names))

    def test_builtin_shims_use_btr_python_with_pinned_fallback(self) -> None:
        shims = ensure_builtin_shims(home=self.home)
        mem_shim = shims["mem"]
        toolbox_shim = shims["toolbox"]
        self.assertEqual(mem_shim.parent, (self.home / "bin").resolve())
        self.assertEqual(toolbox_shim.parent, (self.home / "bin").resolve())

        if os.name != "nt":
            self.assertTrue(os.access(mem_shim, os.X_OK))
            self.assertTrue(os.access(toolbox_shim, os.X_OK))
            text = mem_shim.read_text(encoding="utf-8")
            self.assertIn("#!/bin/sh", text)
            self.assertIn('exec "${BTR_PYTHON:-', text)
            self.assertIn('-m btr.memory "$@"', text)
            self.assertIn(sys.executable, text)

            # Verify BTR_PYTHON overrides the pinned fallback cleanly (separate venv isolation).
            fake_py = self.home / "fake_py.sh"
            fake_py.write_text('#!/bin/sh\necho "FAKE_PY:$*"\n', encoding="utf-8")
            fake_py.chmod(0o755)
            proc = subprocess.run(
                [str(mem_shim), "describe"],
                env={**os.environ, "BTR_PYTHON": str(fake_py)},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.stdout.strip(), "FAKE_PY:-m btr.memory describe")

    def test_search_and_show(self) -> None:
        ensure_builtin_shims(home=self.home)
        hits = search_tools("greeting", home=self.home)
        self.assertEqual([h["tool"].name for h in hits], ["hello_tool"])

        mem_entry = show_tool("mem", home=self.home)
        self.assertIsNotNone(mem_entry)
        assert mem_entry is not None
        self.assertIn("mem describe", mem_entry.body)
        self.assertTrue(os.access(mem_entry.executable, os.X_OK))

    def test_override_precedence_and_bin_dirs(self) -> None:
        # User tool overriding `toolbox` (alphabetically after `mem`) must precede ~/.btr/bin on PATH.
        override_dir = self.user_tools / "toolbox"
        override_dir.mkdir(parents=True)
        (override_dir / "TOOL.md").write_text(
            "---\nname: toolbox\ndescription: Custom overridden toolbox.\n---\nCustom body\n",
            encoding="utf-8",
        )
        exe = override_dir / "toolbox"
        exe.write_text("#!/bin/sh\necho custom-toolbox\n", encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

        tb_entry = show_tool("toolbox", home=self.home)
        assert tb_entry is not None
        self.assertEqual(tb_entry.description, "Custom overridden toolbox.")
        dirs = tool_bin_dirs(home=self.home)
        self.assertIn(override_dir.resolve(), dirs)
        self.assertIn((self.home / "bin").resolve(), dirs)
        self.assertLess(dirs.index(override_dir.resolve()), dirs.index((self.home / "bin").resolve()))

    def test_corrupt_non_utf8_tool_md_skipped_with_warning(self) -> None:
        bad_dir = self.user_tools / "corrupt_tool"
        bad_dir.mkdir(parents=True)
        (bad_dir / "TOOL.md").write_bytes(b"\xff\xfe\x00\x80not-valid-utf8")

        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            tools = discover_tools(home=self.home)
            env = build_shell_env(
                home=self.home,
                memory_db=self.home / "memory.db",
                session_dir=self.home / "sessions" / "s1",
            )
        names = {t.name for t in tools}
        self.assertTrue({"mem", "toolbox", "hello_tool"}.issubset(names))
        self.assertNotIn("corrupt_tool", names)
        self.assertIn("corrupt_tool", stderr_buf.getvalue())
        self.assertIn("PATH", env)

    def test_invalid_frontmatter_names_rejected(self) -> None:
        self.assertFalse(is_valid_tool_name("../escape"))
        self.assertFalse(is_valid_tool_name("a/b"))
        self.assertFalse(is_valid_tool_name("a\\b"))
        self.assertFalse(is_valid_tool_name(".."))
        self.assertFalse(is_valid_tool_name(""))
        self.assertTrue(is_valid_tool_name("my_tool-2.0"))

        bad_dir = self.user_tools / "sneaky"
        bad_dir.mkdir(parents=True)
        (bad_dir / "TOOL.md").write_text("---\nname: ../escape\ndescription: bad\n---\nbody\n", encoding="utf-8")

        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            tools = discover_tools(home=self.home)
        self.assertNotIn("../escape", {t.name for t in tools})
        self.assertIn("invalid tool name", stderr_buf.getvalue())

    @unittest.skipIf(os.name == "nt", "POSIX executable permission test")
    def test_non_executable_posix_tool_listed_with_note_and_not_on_path(self) -> None:
        draft_dir = self.user_tools / "draft_tool"
        draft_dir.mkdir(parents=True)
        (draft_dir / "TOOL.md").write_text(
            "---\nname: draft_tool\ndescription: Draft script.\ntags: [draft]\n---\nUsage.\n",
            encoding="utf-8",
        )
        script = draft_dir / "draft_tool"
        script.write_text("#!/bin/sh\necho draft\n", encoding="utf-8")
        script.chmod(0o644)

        entry = show_tool("draft_tool", home=self.home)
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertEqual(entry.executable, "")
        self.assertEqual(entry.note, "not set to executable")
        self.assertNotIn(draft_dir.resolve(), tool_bin_dirs(home=self.home))

        out_plain = io.StringIO()
        out_json = io.StringIO()
        with mock.patch.dict(os.environ, {"BTR_HOME": str(self.home)}):
            with contextlib.redirect_stdout(out_plain):
                rc1 = toolbox_main(["list"])
            with contextlib.redirect_stdout(out_json):
                rc2 = toolbox_main(["list", "--json"])
        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)
        self.assertIn("draft_tool", out_plain.getvalue())
        self.assertIn("not set to executable", out_plain.getvalue())
        parsed = json.loads(out_json.getvalue())
        draft_json = next(item for item in parsed if item["name"] == "draft_tool")
        self.assertEqual(draft_json["executable"], "")
        self.assertEqual(draft_json["note"], "not set to executable")


if __name__ == "__main__":
    unittest.main()
