"""Tests for Ticket 08: CLI flag dispatch, -p stdin/empty hygiene, exact match/case REPL, and non-destructive /resume."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

from btr.cli import _run_repl
from btr.cli import main as cli_main
from btr.config import Config, ensure_home, save_config
from btr.memory import MemoryStore
from btr.providers.base import Provider, TurnResult, Usage
from btr.registry import PROVIDER_REGISTRY, register_provider
from btr.runtime import SessionRuntime
from btr.session import SessionStore
from btr.types import TranscriptItem, UserItem


class _LoopRecordingProvider(Provider):
    name = "mock-loop"

    def __init__(self, replies: list[str] | None = None, *, model: str | None = None) -> None:
        self.model = model
        self.replies = list(replies or ["ok"])
        self.loop_ids: list[int] = []
        self.prompts: list[str] = []
        self.models_seen: list[str | None] = []

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        self.loop_ids.append(id(asyncio.get_running_loop()))
        self.models_seen.append(self.model)
        user_items = [it.content for it in items if isinstance(it, UserItem)]
        if user_items:
            self.prompts.append(user_items[-1])
        reply = self.replies.pop(0) if self.replies else "done"
        return TurnResult(text=reply, tool_calls=[], usage=Usage(input_tokens=50, output_tokens=10))


class TestCliDispatchAndReplHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = ensure_home(self.root / "btr_home")
        self.workdir = self.root / "work"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_global_home_flag_before_subcommands(self) -> None:
        # Install a custom user tool inside this isolated --home.
        tool_dir = self.home / "tools" / "custom-probe"
        tool_dir.mkdir(parents=True)
        (tool_dir / "TOOL.md").write_text(
            "---\nname: custom-probe\ndescription: Custom probe tool for --home test\n---\nUsage: custom-probe\n",
            encoding="utf-8",
        )
        # Seed memory.db and a saved btr session inside this isolated --home.
        with MemoryStore(self.home / "memory.db") as ms:
            ms.upsert_session("sess-cli-1", source="btr", cwd=str(self.workdir), title="CLI Home Dispatch")
            ms.append_live_event("sess-cli-1", event_type="user", role="user", content="hello from home db")

        # 1. `btr --home <path> toolbox list`
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli_main(["--home", str(self.home), "toolbox", "list"])
        self.assertEqual(rc, 0)
        self.assertIn("custom-probe", out.getvalue())

        # 2. `btr toolbox list --home <path>` (flag after subcommand too)
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out2):
            rc2 = cli_main(["toolbox", "list", "--home", str(self.home)])
        self.assertEqual(rc2, 0)
        self.assertIn("custom-probe", out2.getvalue())

        # 3. `btr --home=<path> mem describe`
        out3 = io.StringIO()
        with contextlib.redirect_stdout(out3):
            rc3 = cli_main([f"--home={self.home}", "mem", "describe", "--json"])
        self.assertEqual(rc3, 0)
        desc = json.loads(out3.getvalue())
        self.assertEqual(desc["sessions_count"], 1)
        self.assertEqual(desc["events_count"], 1)
        self.assertEqual(desc["db_path"], str((self.home / "memory.db").resolve()))

        # 4. `btr --home <path> sessions`
        out4 = io.StringIO()
        with contextlib.redirect_stdout(out4):
            rc4 = cli_main(["--home", str(self.home), "sessions"])
        self.assertEqual(rc4, 0)
        self.assertIn("sess-cli-1", out4.getvalue())
        self.assertIn("CLI Home Dispatch", out4.getvalue())

        # 5. `btr --home <path> import copilot --dry-run`
        empty_cop = self.root / "empty_cop"
        empty_cop.mkdir()
        out5 = io.StringIO()
        with contextlib.redirect_stdout(out5):
            rc5 = cli_main(
                ["--home", str(self.home), "import", "copilot", "--copilot-home", str(empty_cop), "--dry-run"]
            )
        self.assertEqual(rc5, 0)
        self.assertIn(str(self.home / "memory.db"), out5.getvalue())

    def test_headless_prompt_stdin_empty_rejection_and_model_default(self) -> None:
        # Empty `-p ""` fails cleanly with exit code 1 and creates zero sessions.
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc_empty = cli_main(["--home", str(self.home), "-p", ""])
        self.assertEqual(rc_empty, 1)
        self.assertIn("empty", err.getvalue().lower())
        self.assertEqual(list((self.home / "sessions").iterdir()), [])

        # Whitespace-only stdin with `-p -` fails cleanly with exit code 1.
        err2 = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO("   \n\t ")), contextlib.redirect_stderr(err2):
            rc_ws = cli_main(["--home", str(self.home), "-p", "-"])
        self.assertEqual(rc_ws, 1)
        self.assertIn("empty", err2.getvalue().lower())
        self.assertEqual(list((self.home / "sessions").iterdir()), [])

        # Set a non-empty default model in global config, then override with `--model default` + `-p -`!
        save_config(self.home / "config.toml", Config(model="gemini-4-neon"), comment_none=True)
        captured: list[_LoopRecordingProvider] = []
        reg_name = "test-cli-stdin-mock"

        def _make(*, home: Path, config: Config, shell_name: str) -> Provider:
            p = _LoopRecordingProvider(["Stdin reply ok"], model=config.model)
            captured.append(p)
            return p

        try:
            register_provider(reg_name, _make)
            out = io.StringIO()
            with (
                mock.patch("sys.stdin", io.StringIO("Hello from stdin pipe\n")),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = cli_main(
                    [
                        "--home",
                        str(self.home),
                        "--workdir",
                        str(self.workdir),
                        "--provider",
                        reg_name,
                        "--model",
                        "default",
                        "-p",
                        "-",
                        "--json",
                        "--quiet",
                    ]
                )
        finally:
            PROVIDER_REGISTRY.pop(reg_name, None)

        self.assertEqual(rc, 0)
        envelope = json.loads(out.getvalue())
        self.assertEqual(envelope["status"], "done")
        self.assertEqual(envelope["response"], "Stdin reply ok")
        self.assertEqual(captured[0].prompts, ["Hello from stdin pipe\n"])
        self.assertEqual(captured[0].models_seen, [None])

    def test_repl_exact_match_case_commands_and_persistent_event_loop(self) -> None:
        store = SessionStore(self.home)
        provider = _LoopRecordingProvider(["First reply", "Second reply"])
        runtime = SessionRuntime.pending(
            store=store,
            config=Config(workdir=str(self.workdir)),
            provider=provider,
        )
        orig_id = runtime.session_id
        inputs = iter([
            "Turn one prompt",
            "/forking",
            "/renamefoo HijackedTitle",
            "/models",
            "/thinkingxyz",
            "/help extra",
            "Turn two prompt",
            "/quit",
        ])
        err = io.StringIO()
        out = io.StringIO()
        with (
            mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)),
            mock.patch("btr.cli._setup_readline"),
            contextlib.redirect_stderr(err),
            contextlib.redirect_stdout(out),
        ):
            rc = _run_repl(runtime)

        self.assertEqual(rc, 0)
        err_text = err.getvalue()
        self.assertIn("Unknown command '/forking'", err_text)
        self.assertIn("Unknown command '/renamefoo'", err_text)
        self.assertIn("Unknown command '/models'", err_text)
        self.assertIn("Unknown command '/thinkingxyz'", err_text)
        self.assertNotIn("Unknown command '/help'", err_text)
        self.assertIn("/resume [id]", err_text)
        # Session was NOT forked or hijacked by prefix commands!
        self.assertEqual(runtime.session_id, orig_id)
        self.assertNotEqual(runtime.title, "HijackedTitle")
        # Both prompts executed on the exact same persistent asyncio.Runner event loop!
        self.assertEqual(len(provider.loop_ids), 2)
        self.assertEqual(provider.loop_ids[0], provider.loop_ids[1])

    def test_repl_resume_corrupt_or_busy_session_keeps_current_session_alive(self) -> None:
        store = SessionStore(self.home)

        # Create a corrupt session with invalid JSON in transcript.json and NO last_good fallback.
        bad_dir = self.home / "sessions" / "bad-corrupt-sess"
        (bad_dir / ".state").mkdir(parents=True)
        (bad_dir / "transcript.json").write_text("{corrupt json!!!", encoding="utf-8")

        # Create a busy session held open by another handle.
        with store.create(Config(workdir=str(self.workdir)), session_id="busy-other-sess"):
            pass

        p1 = _LoopRecordingProvider(["Initial answer", "Still alive in original session"])
        runtime = SessionRuntime.pending(
            store=store,
            config=Config(workdir=str(self.workdir)),
            provider=p1,
        )
        orig_id = runtime.session_id

        inputs = iter([
            "Turn 1 before failed resumes",
            "/resume bad-corrupt-sess",
            "/resume busy-other-sess",
            "Turn 2 still in original session",
            "/quit",
        ])
        err = io.StringIO()
        out = io.StringIO()
        with (
            store.open("busy-other-sess"),
            mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)),
            mock.patch("btr.cli._setup_readline"),
            contextlib.redirect_stderr(err),
            contextlib.redirect_stdout(out),
        ):
            rc = _run_repl(runtime)

        self.assertEqual(rc, 0)
        err_text = err.getvalue()
        self.assertIn("invalid JSON", err_text)
        self.assertIn("already open in another btr process", err_text)
        # Active session survived both failed /resume calls and answered Turn 2!
        self.assertEqual(runtime.session_id, orig_id)
        self.assertIn("Still alive in original session", out.getvalue())
        self.assertEqual(len(p1.prompts), 2)


if __name__ == "__main__":
    unittest.main()
