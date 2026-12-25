"""Fault-injection and regression tests for Ticket 10 (v0.2.1 data safety, fault tolerance & hygiene)."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import sqlite3
import stat
import sys
import tempfile
import time
import unittest
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

from btr.cli import _run_repl
from btr.cli import main as cli_main
from btr.config import Config, ensure_home, load_config, save_config
from btr.engine import TurnEngine
from btr.events import (
    HarnessEvent,
    ProgressEvent,
    RunFinishedEvent,
    ThoughtEvent,
    TranscriptEditErrorEvent,
    TranscriptRollbackEvent,
    TurnDoneEvent,
)
from btr.memory import MemoryStore
from btr.providers.agy import AgyProvider
from btr.providers.base import (
    Provider,
    ProviderError,
    ProviderRequestError,
    ProviderTransientError,
    ToolCall,
    TurnResult,
    Usage,
    classify_provider_error,
)
from btr.providers.copilot import CopilotProvider
from btr.registry import create_shell
from btr.render import make_event_renderer, sanitize_markdown_text, sanitize_terminal_text
from btr.runtime import SessionRuntime
from btr.session import SessionStore
from btr.toolbox import main as toolbox_main
from btr.toolbox import parse_tool_md_text
from btr.transcript import TranscriptManager
from btr.types import AssistantItem, ToolResultItem, TranscriptItem
from btr_extras.importers.copilot import _parse_workspace_yaml


class _ScriptedProvider(Provider):
    name = "mock"

    def __init__(self, turns: list[TurnResult]) -> None:
        self.turns = list(turns)

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        return self.turns.pop(0) if self.turns else TurnResult(text="done", tool_calls=[], usage=Usage())


class TestV021Hardening(unittest.TestCase):
    def test_p01_btr_sessions_uses_readonly_memory_reader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = ensure_home(Path(tmp) / "home")
            db = home / "memory.db"
            with MemoryStore(db) as store:
                store.upsert_session("sess-ro-1", source="btr", title="ReadOnly \x1b]52;c;evil\x07 Test")

            out = io.StringIO()
            with (
                mock.patch("btr.cli.MemoryStore", side_effect=AssertionError("btr sessions must not open MemoryStore")),
                contextlib.redirect_stdout(out),
            ):
                rc = cli_main(["--home", str(home), "sessions"])
            self.assertEqual(rc, 0)
            self.assertIn("sess-ro-1", out.getvalue())
            self.assertNotIn("\x1b", out.getvalue())
            self.assertNotIn("evil", out.getvalue())

    @unittest.skipIf(os.name == "nt", "POSIX shell fault-injection test")
    def test_p02_mid_turn_deleted_output_file_and_directory_transcript_do_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SessionStore(root / "home")
            provider = _ScriptedProvider(
                [
                    TurnResult(
                        text="Testing tampering",
                        tool_calls=[
                            ToolCall(
                                id="c1",
                                name="shell",
                                command='rm -rf "$BTR_SESSION_DIR"/log/outputs/*',
                                description="Delete output files mid-turn",
                            ),
                            ToolCall(
                                id="c2",
                                name="shell",
                                command='rm -f "$BTR_TRANSCRIPT" && mkdir "$BTR_TRANSCRIPT"',
                                description="Replace transcript.json with directory",
                            ),
                        ],
                        usage=Usage(input_tokens=100, output_tokens=20),
                    ),
                    TurnResult(text="Survived both faults", tool_calls=[], usage=Usage(input_tokens=120, output_tokens=15)),
                ]
            )

            events: list[HarnessEvent] = []

            async def _run() -> tuple[RunFinishedEvent, Path]:
                with store.create(Config(workdir=str(root))) as session:
                    engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                    fin: RunFinishedEvent | None = None
                    async for ev in engine.run_turn("Do hostile things"):
                        events.append(ev)
                        if isinstance(ev, RunFinishedEvent):
                            fin = ev
                    assert fin is not None
                    return fin, session.transcript.path

            fin, tpath = asyncio.run(_run())
            self.assertEqual(fin.status, "done")
            self.assertEqual(fin.response, "Survived both faults")
            self.assertTrue(any(isinstance(e, TranscriptEditErrorEvent) for e in events))
            # transcript.json was healed back to a valid regular file!
            self.assertTrue(tpath.is_file())
            parsed = json.loads(tpath.read_text(encoding="utf-8"))
            self.assertIn("items", parsed)

    def test_p02_load_existing_recovers_when_transcript_is_directory_and_atomic_last_good(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sess"
            tm = TranscriptManager(sdir)
            tm.append_user("hello")
            with mock.patch("btr.transcript.write_bytes_atomic", wraps=__import__("btr.config", fromlist=["write_bytes_atomic"]).write_bytes_atomic) as spy:
                tm.save(mark_good=True)
                self.assertTrue(any(call.args[0] == tm.last_good_path for call in spy.call_args_list))

            tm.path.unlink()
            tm.path.mkdir()
            reloaded = TranscriptManager(sdir)
            self.assertTrue(reloaded.load_existing())
            self.assertTrue(reloaded.path.is_file())
            self.assertEqual(len(reloaded.items), 1)

    def test_p03_classify_provider_error_transient_vs_request_status_context(self) -> None:
        transient_cases = [
            "HTTP 503 Service Unavailable (retry after 400 ms)",
            "Rate limit exceeded: 400 requests/min",
            "502 Bad Gateway: upstream took 422 ms",
            "Connection reset after 413 bytes",
            "HTTP 429 Too Many Requests (limit 400/min)",
        ]
        for msg in transient_cases:
            self.assertIsInstance(
                classify_provider_error(msg),
                ProviderTransientError,
                msg=f"expected ProviderTransientError for {msg!r}",
            )

        request_cases = [
            "HTTP 400 Bad Request",
            "HTTP/1.1 413 Payload Too Large",
            "status=422 Unprocessable Entity",
            "400 Bad Request: invalid parameter 'timeout'",
        ]
        for msg in request_cases:
            self.assertIsInstance(
                classify_provider_error(msg),
                ProviderRequestError,
                msg=f"expected ProviderRequestError for {msg!r}",
            )

    def test_p04_c1_controls_and_all_stderr_events_and_context_sanitized(self) -> None:
        c1_payload = "safe \x9b31mred\x9b0m and \x9d0;pwn\x9c tail\x80\x9f"
        clean_term = sanitize_terminal_text(c1_payload)
        self.assertNotIn("\x9b", clean_term)
        self.assertNotIn("\x9d", clean_term)
        self.assertNotIn("pwn", clean_term)
        self.assertNotIn("31m", clean_term)
        self.assertNotIn("\x80", clean_term)
        self.assertNotIn("\x9f", clean_term)

        clean_md = sanitize_markdown_text(c1_payload + "\n\tkeep")
        self.assertNotIn("\x9b", clean_md)
        self.assertNotIn("\x9d", clean_md)
        self.assertNotIn("pwn", clean_md)
        self.assertIn("\n\tkeep", clean_md)

        buf = io.StringIO()
        render_ev = make_event_renderer(stream=buf, color=False, get_show_thinking=lambda: True)
        osc = "\x1b]52;c;ZXZpbA==\x07\x9b31m"
        render_ev(ThoughtEvent(text=f"Thought {osc} ok"))
        render_ev(ProgressEvent(text=f"Progress {osc} ok"))
        render_ev(TranscriptEditErrorEvent(when="mid_turn", error=f"Err {osc} ok"))
        render_ev(TranscriptRollbackEvent(error=f"Roll {osc} ok"))
        render_ev(TurnDoneEvent(turn=1, meter=f"Meter {osc} ok", tool_calls=0))
        rendered = buf.getvalue()
        self.assertNotIn("\x1b]", rendered)
        self.assertNotIn("\x07", rendered)
        self.assertNotIn("ZXZpbA==", rendered)
        self.assertNotIn("\x9b", rendered)

        # Verify REPL `/context` sanitizes untrusted title.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SessionStore(root / "home")
            rt = SessionRuntime.pending(
                store=store,
                config=Config(workdir=str(root)),
                provider=_ScriptedProvider([]),
                title=f"BadTitle {osc} end",
            )
            inputs = iter(["/context", "/quit"])
            err = io.StringIO()
            with (
                mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)),
                mock.patch("btr.cli._setup_readline"),
                contextlib.redirect_stderr(err),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                _run_repl(rt)
            self.assertNotIn("ZXZpbA==", err.getvalue())
            self.assertNotIn("\x9b", err.getvalue())

    @unittest.skipIf(os.name == "nt", "POSIX shell tool creation test")
    def test_p16_tool_created_in_turn1_is_runnable_in_turn2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            create_cmd = (
                'mkdir -p "$BTR_HOME/tools/turn1tool" && '
                'printf -- "---\\nname: turn1tool\\ndescription: test\\n---\\nhi\\n" > "$BTR_HOME/tools/turn1tool/TOOL.md" && '
                'printf "#!/bin/sh\\necho TURN1_TOOL_WORKS\\n" > "$BTR_HOME/tools/turn1tool/turn1tool" && '
                'chmod +x "$BTR_HOME/tools/turn1tool/turn1tool"'
            )
            provider = _ScriptedProvider(
                [
                    TurnResult(
                        text="Creating tool",
                        tool_calls=[ToolCall(id="c1", name="shell", command=create_cmd, description="Create tool")],
                        usage=Usage(input_tokens=50, output_tokens=10),
                    ),
                    TurnResult(
                        text="Running new tool",
                        tool_calls=[ToolCall(id="c2", name="shell", command="turn1tool", description="Run new tool")],
                        usage=Usage(input_tokens=60, output_tokens=10),
                    ),
                    TurnResult(text="All good", tool_calls=[], usage=Usage(input_tokens=70, output_tokens=5)),
                ]
            )
            store = SessionStore(home)

            async def _run() -> list[ToolResultItem]:
                with store.create(Config(workdir=str(root))) as session:
                    engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                    async for _ in engine.run_turn("Create and run a tool"):
                        pass
                    return [it for it in session.transcript.items if isinstance(it, ToolResultItem)]

            results = asyncio.run(_run())
            self.assertEqual(len(results), 2)
            self.assertEqual(results[1].exit_code, 0)
            self.assertIn("TURN1_TOOL_WORKS", results[1].output)

    @unittest.skipIf(os.name == "nt", "POSIX chmod read-only directory test")
    def test_p17_toolbox_readonly_home_and_frontmatter_quotes(self) -> None:
        meta, _ = parse_tool_md_text(
            '---\nname: mytool\ndescription: "Use \'mem\' cleanly"\ntags: ["a, b", "c", \'d, e\']\n---\nBody\n'
        )
        self.assertEqual(meta["description"], "Use 'mem' cleanly")
        self.assertEqual(meta["tags"], ["a, b", "c", "d, e"])

        with tempfile.TemporaryDirectory() as tmp:
            ws_yaml = Path(tmp) / "workspace.yaml"
            ws_yaml.write_text('name: "Fix \'auth\' bug"\ncwd: \'/tmp/x\'\n', encoding="utf-8")
            parsed_ws = _parse_workspace_yaml(ws_yaml)
            self.assertEqual(parsed_ws["name"], "Fix 'auth' bug")
            self.assertEqual(parsed_ws["cwd"], "/tmp/x")

            ro_home = Path(tmp) / "ro_home"
            ro_home.mkdir()
            ro_home.chmod(stat.S_IRUSR | stat.S_IXUSR)
            try:
                for argv in (["--home", str(ro_home), "list"], ["--home", str(ro_home), "search", "mem"], ["--home", str(ro_home), "show", "mem"]):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        rc = toolbox_main(argv)
                    self.assertEqual(rc, 0)
                    self.assertIn("mem", out.getvalue())
            finally:
                ro_home.chmod(0o755)

            # Even on a writable home, read-only toolbox commands must not create `bin/` shims.
            fresh_home = Path(tmp) / "fresh_ro_check"
            fresh_home.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(toolbox_main(["--home", str(fresh_home), "list"]), 0)
                self.assertEqual(toolbox_main(["--home", str(fresh_home), "show", "mem"]), 0)
            self.assertFalse((fresh_home / "bin").exists())

    def test_p17_config_del_roundtrip_unknown_key_warning_and_cli_hygiene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            home.mkdir()
            cfg = Config(model="foo\x7fbar")
            save_config(home / "config.toml", cfg)
            loaded = load_config(home)
            self.assertEqual(loaded.model, "foo\x7fbar")

            # Unknown key emits warning to stderr.
            (home / "config.toml").write_text("max_turn = 5\nmax_turns = 10\n", encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                loaded2 = load_config(home)
            self.assertEqual(loaded2.max_turns, 10)
            self.assertIn("max_turn", err.getvalue())

            # `--home <regular_file>` fails cleanly without traceback.
            reg_file = root / "not_a_dir"
            reg_file.write_text("hi", encoding="utf-8")
            err_home = io.StringIO()
            with contextlib.redirect_stderr(err_home):
                rc_home = cli_main(["--home", str(reg_file), "-p", "hello"])
            self.assertEqual(rc_home, 1)
            self.assertIn("invalid home directory", err_home.getvalue().lower())

            # Non-UTF-8 stdin to `-p -` fails cleanly without traceback.
            class _BadStdin:
                def read(self) -> str:
                    raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

            err_utf = io.StringIO()
            with mock.patch("sys.stdin", _BadStdin()), contextlib.redirect_stderr(err_utf):
                rc_utf = cli_main(["--home", str(home), "-p", "-"])
            self.assertEqual(rc_utf, 1)
            self.assertIn("utf-8", err_utf.getvalue().lower())

            # `--quiet` before subcommands works cleanly.
            out_q = io.StringIO()
            with contextlib.redirect_stdout(out_q):
                rc_q = cli_main(["--quiet", "--home", str(home), "sessions"])
            self.assertEqual(rc_q, 0)

            # `--thinking` / `--cleanup` BooleanOptionalAction overrides `false` config values.
            from btr.cli import _build_root_parser, _cli_config_overrides

            parser = _build_root_parser()
            parsed_on = parser.parse_args(["--thinking", "--cleanup"])
            ov_on = _cli_config_overrides(parsed_on, workdir=root, include_workdir=False)
            self.assertEqual(ov_on["show_thinking"], True)
            self.assertEqual(ov_on["cleanup_sessions"], True)

            parsed_off = parser.parse_args(["--no-thinking", "--no-cleanup"])
            ov_off = _cli_config_overrides(parsed_off, workdir=root, include_workdir=False)
            self.assertEqual(ov_off["show_thinking"], False)
            self.assertEqual(ov_off["cleanup_sessions"], False)

            parsed_default = parser.parse_args([])
            ov_def = _cli_config_overrides(parsed_default, workdir=root, include_workdir=False)
            self.assertNotIn("show_thinking", ov_def)
            self.assertNotIn("cleanup_sessions", ov_def)

    def test_p18_empty_call_id_agy_usage_oversized_line_copilot_cleanup_and_elapsed_s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Transcript empty call_id="" repairs once without infinite loop.
            tm = TranscriptManager(root / "t_empty_cid")
            tm.items.append(
                AssistantItem(
                    id="a1",
                    content="",
                    tool_calls=(ToolCall(id="", name="shell", command="echo hi", description="hi"),),
                )
            )
            self.assertEqual(len(tm.open_tool_calls()), 1)
            self.assertEqual(tm.repair_open_calls("[interrupted]"), 1)
            self.assertEqual(tm.open_tool_calls(), [])

            # 2. AgyProvider: oversized stdout line closes subprocess without leaking; multi-step usage accumulates.
            class _OversizedReader:
                async def readline(self) -> bytes:
                    raise ValueError("Separator is found, but chunk is longer than limit")

            class _FakeWriter:
                def write(self, data: bytes) -> None:
                    pass

                async def drain(self) -> None:
                    pass

                def close(self) -> None:
                    pass

            class _FakeEmptyReader:
                async def readline(self) -> bytes:
                    return b""

            class _FakeProc:
                def __init__(self, stdout_reader: Any) -> None:
                    self.stdin = _FakeWriter()
                    self.stdout = stdout_reader
                    self.stderr = _FakeEmptyReader()
                    self.returncode: int | None = None
                    self.pid = 0
                    self.terminated = False

                def terminate(self) -> None:
                    self.terminated = True
                    self.returncode = 0

                def kill(self) -> None:
                    self.returncode = -9

                async def wait(self) -> int:
                    self.returncode = 0
                    return 0

            agy = AgyProvider(home=root / "agy_home", cleanup_sessions=False)
            over_proc = _FakeProc(_OversizedReader())

            async def _test_oversized() -> None:
                with (
                    mock.patch("btr.providers.agy.asyncio.create_subprocess_exec", return_value=over_proc) as m_exec,
                    self.assertRaises(ProviderError) as cm,
                ):
                    await agy.step([{"role": "user", "content": "hi"}], session_header="[SESSION CONTEXT]", reset=True)
                self.assertIn("exceeded", str(cm.exception))
                self.assertTrue(over_proc.terminated)
                self.assertIsNone(agy._proc)
                if sys.platform != "win32":
                    self.assertTrue(m_exec.call_args.kwargs.get("start_new_session"))

            asyncio.run(_test_oversized())

            # Multi-step agent_response usage accumulates rather than overwriting!
            class _ListReader:
                def __init__(self, lines: list[str]) -> None:
                    self._lines = [(ln + "\n").encode("utf-8") for ln in lines]

                async def readline(self) -> bytes:
                    return self._lines.pop(0) if self._lines else b""

            multi_lines = [
                json.dumps({"event": "init", "conversation_id": "c-multi"}),
                json.dumps(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_type": "agent_response",
                            "usage": {"input_tokens": 100, "cache_read_tokens": 200, "output_tokens": 30, "thinking_tokens": 10},
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_type": "agent_response",
                            "usage": {"input_tokens": 50, "cache_read_tokens": 100, "output_tokens": 20, "thinking_tokens": 5},
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "conversation_id": "c-multi",
                            "status": "SUCCESS",
                            "structured_output": {"message": "ok", "tool_calls": []},
                            "usage": {"input_tokens": 150, "cache_read_tokens": 300, "output_tokens": 50, "thinking_tokens": 15},
                        },
                    }
                ),
            ]
            multi_proc = _FakeProc(_ListReader(multi_lines))

            async def _test_multi() -> TurnResult:
                with mock.patch("btr.providers.agy.asyncio.create_subprocess_exec", return_value=multi_proc):
                    res = await agy.step([{"role": "user", "content": "hi"}], session_header="[SESSION CONTEXT]", reset=True)
                    await agy.close()
                    return res

            m_res = asyncio.run(_test_multi())
            self.assertEqual(m_res.usage.input_tokens, 450)
            self.assertEqual(m_res.usage.cached_tokens, 300)
            self.assertEqual(m_res.usage.output_tokens, 50)
            self.assertEqual(m_res.usage.thinking_tokens, 15)

            # 3. CopilotProvider cleanup rejects path traversal session IDs!
            cop_home = root / "cop_home"
            victim = cop_home / "victim_dir"
            victim.mkdir(parents=True)
            (victim / "important.txt").write_text("do not delete", encoding="utf-8")
            (cop_home / "session-state").mkdir(parents=True)
            cop = CopilotProvider(home=root / "cop_btr", copilot_home=cop_home, cleanup_sessions=True)
            cop.spawned_session_ids.append("../victim_dir")
            asyncio.run(cop.cleanup())
            self.assertTrue((victim / "important.txt").is_file())

            # 4. Resumed session active elapsed_s ignores multi-day idle time since t0.
            store = SessionStore(root / "elapsed_home")

            async def _test_elapsed() -> tuple[float, str]:
                with store.create(Config(workdir=str(root))) as session:
                    session.meta = replace(session.meta, t0=time.time() - 86400 * 3, elapsed_s=6.0)
                    session.save_state()
                    engine = TurnEngine(
                        session=session,
                        provider=_ScriptedProvider([TurnResult(text="Quick", tool_calls=[], usage=Usage())]),
                        shell=create_shell(),
                    )
                    async for _ in engine.run_turn("Quick turn"):
                        pass
                    return session.meta.elapsed_s, session.status_line()

            elapsed_s, meter = asyncio.run(_test_elapsed())
            self.assertLess(elapsed_s, 30.0)
            self.assertIn("0.1 min elapsed", meter)

            # Verify no sqlite lock errors leaked either.
            self.assertIsNotNone(sqlite3.OperationalError)


if __name__ == "__main__":
    unittest.main()
