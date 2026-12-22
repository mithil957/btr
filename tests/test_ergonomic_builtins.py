"""Tests for Ticket 11: compact `mem` formats + `mem session`, built-in `ctx` CLI, and REPL `/edit` + `/export`."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

from btr import session_ops
from btr.cli import _run_repl
from btr.cli import main as cli_main
from btr.config import Config, ensure_home, load_config, save_config
from btr.ctx import main as ctx_main
from btr.engine import TurnEngine
from btr.events import RunFinishedEvent, TranscriptEditEvent
from btr.memory import MemoryStore
from btr.memory import main as mem_main
from btr.providers.base import Provider, ToolCall, TurnResult, Usage
from btr.registry import create_shell
from btr.runtime import SessionRuntime
from btr.session import SessionStore
from btr.toolbox import discover_tools, ensure_builtin_shims, show_tool
from btr.transcript import TranscriptManager, parse_transcript
from btr.types import HarnessNote, ToolResultItem, TranscriptItem, UserItem


class _RecordingProvider(Provider):
    name = "mock"

    def __init__(self, turns: list[TurnResult] | None = None) -> None:
        self.turns = list(turns or [])
        self.prompts_seen: list[str] = []

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        users = [it.content for it in items if isinstance(it, UserItem)]
        if users:
            self.prompts_seen.append(users[-1])
        return self.turns.pop(0) if self.turns else TurnResult(text="Final reply", tool_calls=[], usage=Usage())


class TestCompactMemAndSessionShortcut(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "memory.db"
        with MemoryStore(self.db_path) as store:
            store.upsert_session("20261220-100000-aaa111", source="btr", cwd="/proj", title="Auth Debug", model="neon")
            store.upsert_session("20261220-100000-aaa111", source="agy-cli", cwd="/proj", title="AGY Same ID", model="neon")
            for seq, (etype, role, text) in enumerate(
                [
                    ("user", "user", "First user prompt about rate limiting"),
                    ("assistant", "assistant", "Checking auth.py\twith\nmultiline output"),
                    ("tool_call", "assistant", "pytest -q"),
                    ("tool_result", "tool", "X" * 300),
                    ("user", "user", "Second user prompt confirming fix"),
                    ("assistant", "assistant", "All tests green!"),
                ]
            ):
                store.append_event(
                    "20261220-100000-aaa111",
                    seq,
                    source="btr",
                    event_type=etype,
                    role=role,
                    content=text,
                )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_mem_query_compact_default_and_all_formats(self) -> None:
        sql = "SELECT seq, event_type, role, content FROM events WHERE source = 'btr' ORDER BY seq"

        out_compact = io.StringIO()
        out_pretty = io.StringIO()
        out_jsonl = io.StringIO()
        out_tsv = io.StringIO()
        out_table = io.StringIO()

        with contextlib.redirect_stdout(out_compact):
            self.assertEqual(mem_main(["--db", str(self.db_path), "query", sql]), 0)
        with contextlib.redirect_stdout(out_pretty):
            self.assertEqual(mem_main(["--db", str(self.db_path), "query", sql, "--format", "pretty"]), 0)
        with contextlib.redirect_stdout(out_jsonl):
            self.assertEqual(mem_main(["--db", str(self.db_path), "query", sql, "--format", "jsonl"]), 0)
        with contextlib.redirect_stdout(out_tsv):
            self.assertEqual(mem_main(["--db", str(self.db_path), "query", sql, "--format", "tsv"]), 0)
        with contextlib.redirect_stdout(out_table):
            self.assertEqual(mem_main(["--db", str(self.db_path), "query", sql, "--format", "table"]), 0)

        compact_txt = out_compact.getvalue().strip()
        pretty_txt = out_pretty.getvalue().strip()
        # Compact default is valid single-line JSON and meaningfully smaller than pretty JSON.
        self.assertEqual(len(compact_txt.splitlines()), 1)
        self.assertGreater(len(pretty_txt.splitlines()), 20)
        self.assertLess(len(compact_txt), int(len(pretty_txt) * 0.85))
        self.assertEqual(json.loads(compact_txt), json.loads(pretty_txt))

        # JSONL emits one compact JSON object per row.
        jsonl_lines = [ln for ln in out_jsonl.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(jsonl_lines), 6)
        first_obj = json.loads(jsonl_lines[0])
        self.assertEqual(first_obj["seq"], 0)
        self.assertEqual(first_obj["event_type"], "user")

        # TSV escapes embedded tabs and newlines so every row has exact column count.
        tsv_lines = out_tsv.getvalue().splitlines()
        self.assertEqual(len(tsv_lines), 7)
        self.assertEqual(tsv_lines[0], "seq\tevent_type\trole\tcontent")
        for row_line in tsv_lines[1:]:
            self.assertEqual(len(row_line.split("\t")), 4)
        self.assertIn("\\t", tsv_lines[2])
        self.assertIn("\\n", tsv_lines[2])

        self.assertIn("6 row(s)", out_table.getvalue())

    def test_mem_session_shortcut_filters_and_disambiguation(self) -> None:
        # Ambiguous across sources when --source omitted -> clean error.
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc_amb = mem_main(["--db", str(self.db_path), "session", "20261220-100000"])
        self.assertEqual(rc_amb, 1)
        self.assertIn("ambiguous", err.getvalue().lower())

        # Scoped by --source + --tail + --max-chars + --json.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = mem_main(
                [
                    "--db",
                    str(self.db_path),
                    "session",
                    "20261220-100000",
                    "--source",
                    "btr",
                    "--tail",
                    "3",
                    "--max-chars",
                    "40",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(len(out.getvalue().strip().splitlines()), 1)
        self.assertEqual([e["seq"] for e in data["events"]], [3, 4, 5])
        self.assertIn("chars truncated", data["events"][0]["content"])

        # `--user-only` returns only user prompts in human-readable format.
        out_user = io.StringIO()
        with contextlib.redirect_stdout(out_user):
            rc_u = mem_main(
                [
                    "--db",
                    str(self.db_path),
                    "session",
                    "20261220-100000-aaa111",
                    "--source",
                    "btr",
                    "--user-only",
                ]
            )
        self.assertEqual(rc_u, 0)
        txt = out_user.getvalue()
        self.assertIn("First user prompt", txt)
        self.assertIn("Second user prompt", txt)
        self.assertNotIn("All tests green!", txt)


class TestCtxCliAndPackaging(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tm = TranscriptManager(self.root / "sess")
        self.tm.append_user("Investigate slow build")
        self.tm.append_assistant(
            "Running make",
            [{"id": "c1", "name": "shell", "command": "make", "description": "Run make"}],
        )
        self.tm.append_tool_result(
            "c1",
            command="make",
            exit_code=1,
            output="gcc error line\n" * 400,
            output_path="/tmp/t001_c1.txt",
        )
        self.tm.append_assistant("Fixed makefile.")
        self.tm.append_user("Now run tests")
        self.tm.save(mark_good=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_ctx_stats_show_dry_run_single_tool_prune_and_pairing_guard(self) -> None:
        tpath = str(self.tm.path)

        # 1. stats
        out_stats = io.StringIO()
        with contextlib.redirect_stdout(out_stats):
            self.assertEqual(ctx_main(["stats", "--transcript", tpath, "--json"]), 0)
        stats = json.loads(out_stats.getvalue())
        self.assertEqual(stats["item_count"], 5)
        self.assertGreater(stats["items"][2]["chars"], 5000)

        # 2. show
        out_show = io.StringIO()
        with contextlib.redirect_stdout(out_show):
            self.assertEqual(ctx_main(["show", "0,2", "--transcript", tpath, "--max-chars", "50"]), 0)
        self.assertIn("Investigate slow build", out_show.getvalue())
        self.assertIn("chars truncated", out_show.getvalue())

        # 3. dry-run leaves transcript untouched
        before_bytes = self.tm.path.read_bytes()
        out_dry = io.StringIO()
        with contextlib.redirect_stdout(out_dry):
            self.assertEqual(
                ctx_main(["prune", "2", "--summary", "make failed on missing header", "--dry-run", "--transcript", tpath]),
                0,
            )
        self.assertEqual(self.tm.path.read_bytes(), before_bytes)
        self.assertIn("[dry-run]", out_dry.getvalue())

        # 4. Refusing to split tool_call/tool_result pair across range boundary
        err_split = io.StringIO()
        with contextlib.redirect_stderr(err_split):
            rc_split = ctx_main(["prune", "0:1", "--summary", "bad split", "--transcript", tpath])
        self.assertEqual(rc_split, 1)
        self.assertIn("refusing to split", err_split.getvalue().lower())
        self.assertEqual(self.tm.path.read_bytes(), before_bytes)

        err_split2 = io.StringIO()
        with contextlib.redirect_stderr(err_split2):
            rc_split2 = ctx_main(["prune", "2:3", "--summary", "bad split 2", "--transcript", tpath])
        self.assertEqual(rc_split2, 1)
        self.assertIn("refusing to split", err_split2.getvalue().lower())

        # 5. Pruning single ToolResultItem preserves role="tool" and call_id="c1"!
        out_p1 = io.StringIO()
        with contextlib.redirect_stdout(out_p1):
            self.assertEqual(
                ctx_main(["prune", "2", "--summary", "make failed on missing foo.h", "--transcript", tpath]),
                0,
            )
        reloaded = parse_transcript(self.tm.path.read_bytes())
        self.assertEqual(len(reloaded), 5)
        self.assertIsInstance(reloaded[2], ToolResultItem)
        assert isinstance(reloaded[2], ToolResultItem)
        self.assertEqual(reloaded[2].call_id, "c1")
        self.assertIn("[pruned: make failed on missing foo.h", reloaded[2].output)
        self.assertIn("/tmp/t001_c1.txt", reloaded[2].output)

        # 6. Pruning full paired turn range 1:3 collapses cleanly into a HarnessNote!
        out_p2 = io.StringIO()
        with contextlib.redirect_stdout(out_p2):
            self.assertEqual(
                ctx_main(["prune", "1:3", "--summary", "Fixed makefile after initial build error", "--transcript", tpath]),
                0,
            )
        collapsed = parse_transcript(self.tm.path.read_bytes())
        self.assertEqual(len(collapsed), 3)
        self.assertIsInstance(collapsed[0], UserItem)
        self.assertIsInstance(collapsed[1], HarnessNote)
        self.assertIsInstance(collapsed[2], UserItem)

    @unittest.skipIf(os.name == "nt", "POSIX ctx shim + shell test")
    def test_ctx_packaged_in_toolbox_shims_cli_and_live_turn_engine(self) -> None:
        home = ensure_home(self.root / "home")
        shims = ensure_builtin_shims(home=home)
        self.assertIn("ctx", shims)
        self.assertTrue(os.access(shims["ctx"], os.X_OK))
        self.assertIn("btr.ctx", shims["ctx"].read_text(encoding="utf-8"))

        names = {t.name for t in discover_tools(home=home)}
        self.assertIn("ctx", names)
        ctx_entry = show_tool("ctx", home=home)
        assert ctx_entry is not None
        self.assertIn("ctx prune", ctx_entry.body)

        # CLI `btr ctx stats` dispatch works.
        out_cli = io.StringIO()
        with contextlib.redirect_stdout(out_cli):
            self.assertEqual(cli_main(["ctx", "stats", "--transcript", str(self.tm.path)]), 0)
        self.assertIn("Total: 5 item(s)", out_cli.getvalue())

        # Live TurnEngine: model calls `ctx prune 2 --summary ...` via shell and TurnEngine loads it cleanly!
        store = SessionStore(home)
        provider = _RecordingProvider(
            [
                TurnResult(
                    text="Running noisy command",
                    tool_calls=[
                        ToolCall(
                            id="c_noise",
                            name="shell",
                            command='"$BTR_PYTHON" -c \'print("NOISE" * 500)\'',
                            description="Emit noise",
                        )
                    ],
                    usage=Usage(input_tokens=100, output_tokens=20),
                ),
                TurnResult(
                    text="Pruning noisy output via ctx",
                    tool_calls=[
                        ToolCall(
                            id="c_prune",
                            name="shell",
                            command='ctx prune 2 --summary "Emitted 2500 chars of NOISE"',
                            description="Prune item 2",
                        )
                    ],
                    usage=Usage(input_tokens=200, output_tokens=20),
                ),
                TurnResult(text="Pruned cleanly!", tool_calls=[], usage=Usage(input_tokens=120, output_tokens=10)),
            ]
        )
        events: list[Any] = []

        async def _drive() -> tuple[RunFinishedEvent, list[TranscriptItem]]:
            with store.create(Config(workdir=str(self.root))) as session:
                engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                fin: RunFinishedEvent | None = None
                async for ev in engine.run_turn("Generate noise then prune it"):
                    events.append(ev)
                    if isinstance(ev, RunFinishedEvent):
                        fin = ev
                assert fin is not None
                return fin, list(session.transcript.items)

        fin, final_items = asyncio.run(_drive())
        self.assertEqual(fin.status, "done")
        self.assertEqual(fin.transcript_edits, 1)
        self.assertTrue(any(isinstance(e, TranscriptEditEvent) for e in events))
        tool_item = next(it for it in final_items if isinstance(it, ToolResultItem) and it.call_id == "c_noise")
        self.assertIn("[pruned: Emitted 2500 chars of NOISE", tool_item.output)


class TestReplEditAndExport(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = ensure_home(self.root / "home")
        self.workdir = self.root / "work"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_session_ops_export_markdown_and_export_dir_config(self) -> None:
        export_dir = self.root / "obsidian_exports"
        cfg = Config(workdir=str(self.workdir), export_dir=str(export_dir), model="gemini-4-neon")
        save_config(self.home / "config.toml", cfg)
        self.assertEqual(load_config(self.home).export_dir, str(export_dir))

        store = SessionStore(self.home)
        with store.create(cfg, session_id="20261222-120000-exp111", title="Obsidian Export") as sess:
            sess.transcript.append_user("Explain the 3-ring design")
            sess.transcript.append_assistant(
                "Checking DESIGN.md",
                [{"id": "c1", "name": "shell", "command": "cat DESIGN.md", "description": "Read DESIGN.md"}],
            )
            sess.transcript.append_tool_result("c1", command="cat DESIGN.md", exit_code=0, output="RAW_TOOL_NOISE")
            sess.transcript.append_assistant("Here is the clean summary of the 3-ring design.")
            sess.transcript.append_harness_note("[btr] turn 1 | context 500 tokens")
            sess.transcript.save(mark_good=True)

            # Default prose export skips raw tool output and [btr] meter notes.
            prose_md = session_ops.export_markdown(sess, include_tools=False)
            self.assertIn('session_id: "20261222-120000-exp111"', prose_md)
            self.assertIn('title: "Obsidian Export"', prose_md)
            self.assertIn("## User", prose_md)
            self.assertIn("Here is the clean summary", prose_md)
            self.assertNotIn("RAW_TOOL_NOISE", prose_md)
            self.assertNotIn("[btr] turn 1", prose_md)

            # Full export includes tool calls, tool output, and harness notes.
            full_md = session_ops.export_markdown(sess, include_tools=True)
            self.assertIn("RAW_TOOL_NOISE", full_md)
            self.assertIn("cat DESIGN.md", full_md)
            self.assertIn("[btr] turn 1", full_md)

            # Path resolution honors export_dir and explicit path override.
            self.assertEqual(
                session_ops.resolve_export_path(sess),
                (export_dir / "20261222-120000-exp111.md").resolve(),
            )
            self.assertEqual(
                session_ops.resolve_export_path(sess, "notes/custom.md"),
                (self.workdir / "notes/custom.md").resolve(),
            )

    @unittest.skipIf(os.name == "nt", "POSIX fake editor script test")
    def test_repl_edit_and_export_commands(self) -> None:
        export_dir = self.root / "vault"
        editor_script = self.root / "fake_editor.sh"
        editor_script.write_text(
            '#!/bin/sh\n'
            'if grep -q "CANCEL_ME" "$1"; then\n'
            '  : > "$1"\n'
            'else\n'
            '  printf "Drafted from editor\\nSecond line\\n" > "$1"\n'
            'fi\n',
            encoding="utf-8",
        )
        editor_script.chmod(editor_script.stat().st_mode | stat.S_IXUSR)

        store = SessionStore(self.home)
        provider = _RecordingProvider(
            [TurnResult(text="Received your drafted prompt!", tool_calls=[], usage=Usage(input_tokens=40, output_tokens=10))]
        )
        runtime = SessionRuntime.pending(
            store=store,
            config=Config(workdir=str(self.workdir), export_dir=str(export_dir)),
            provider=provider,
        )

        explicit_out = self.root / "explicit_full.md"
        inputs = iter(
            [
                "/edit CANCEL_ME",
                "/edit",
                "/export",
                f"/export {explicit_out} --full",
                "/quit",
            ]
        )
        err = io.StringIO()
        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"VISUAL": str(editor_script), "EDITOR": str(editor_script)}),
            mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)),
            mock.patch("btr.cli._setup_readline"),
            contextlib.redirect_stderr(err),
            contextlib.redirect_stdout(out),
        ):
            rc = _run_repl(runtime)

        self.assertEqual(rc, 0)
        self.assertIn("(edit cancelled)", err.getvalue())
        self.assertEqual(provider.prompts_seen, ["Drafted from editor\nSecond line"])
        default_export = export_dir / f"{runtime.session_id}.md"
        self.assertTrue(default_export.is_file())
        self.assertIn("Drafted from editor", default_export.read_text(encoding="utf-8"))
        self.assertTrue(explicit_out.is_file())
        self.assertIn("Received your drafted prompt!", explicit_out.read_text(encoding="utf-8"))

        # Verify `python -m btr.ctx` entrypoint works as invoked by ~/.btr/bin/ctx.
        proc = subprocess.run(
            [sys.executable, "-m", "btr.ctx", "stats", "--transcript", str(runtime.transcript_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Total:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
