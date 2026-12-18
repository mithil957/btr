"""Tests for 3-ring architecture: Ring 1 TurnEngine, Ring 2 SessionStore, Ring 3 session_ops, lazy REPL, and registries."""
from __future__ import annotations

import ast
import asyncio
import io
import tempfile
import unittest
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

from btr import session_ops
from btr.cli import _run_repl
from btr.cli import main as cli_main
from btr.config import Config
from btr.engine import TurnEngine
from btr.events import HarnessEvent, RunFinishedEvent, ThoughtEvent
from btr.memory import MemoryReader
from btr.providers.base import Provider, TurnResult, Usage
from btr.registry import (
    PROVIDER_REGISTRY,
    SHELL_REGISTRY,
    create_provider,
    create_shell,
    register_provider,
    register_shell,
    resolve_provider_name,
    resolve_shell_name,
)
from btr.runtime import SessionRuntime
from btr.session import SessionStore
from btr.shell import PosixBashExecutor
from btr.types import TranscriptItem, UserItem


class _ScriptedProvider(Provider):
    name = "mock"

    def __init__(self, replies: list[tuple[str, str]] | None = None) -> None:
        self.replies = list(replies or [])
        self.calls: list[dict[str, Any]] = []
        self.closed_count = 0
        self.cleanup_count = 0
        self.model_history: list[str | None] = []

    def set_model(self, model: str | None) -> None:
        super().set_model(model)
        self.model_history.append(model)

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        self.calls.append({"reset": reset, "items": list(items), "model": self.model})
        text, thought = self.replies.pop(0) if self.replies else ("ok", "brief thought")
        return TurnResult(
            text=text,
            thoughts=thought,
            tool_calls=[],
            usage=Usage(input_tokens=1000, cached_tokens=600, output_tokens=40, thinking_tokens=20),
            model=self.model or "mock-frontier-1",
        )

    async def close(self) -> None:
        self.closed_count += 1

    async def cleanup(self) -> None:
        self.cleanup_count += 1
        await self.close()


async def _run_turn(engine: TurnEngine, prompt: str) -> tuple[RunFinishedEvent, list[HarnessEvent]]:
    events: list[HarnessEvent] = []
    finished: RunFinishedEvent | None = None
    async for ev in engine.run_turn(prompt):
        events.append(ev)
        if isinstance(ev, RunFinishedEvent):
            finished = ev
    assert finished is not None
    return finished, events


class TestSessionOpsAndThreeRingArchitecture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "btr_home"
        self.workdir = self.root / "repo"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_rename_fork_rewind_set_model_and_engine_auto_reset(self) -> None:
        p1 = _ScriptedProvider([
            ("First answer", "Thought 1"),
            ("Second answer", "Thought 2"),
            ("Third answer after rewind", "Thought 3"),
            ("Fourth answer after model switch", "Thought 4"),
        ])
        store = SessionStore(self.home)
        shell = create_shell()

        with store.create(Config(workdir=str(self.workdir))) as session:
            engine = TurnEngine(session=session, provider=p1, shell=shell)
            _, ev1 = asyncio.run(_run_turn(engine, "First prompt"))
            _, ev2 = asyncio.run(_run_turn(engine, "Second prompt"))

            # Typed ThoughtEvent emitted and meter shows 60% cache hit rate.
            self.assertTrue(any(isinstance(e, ThoughtEvent) for e in ev1))
            self.assertTrue(any(isinstance(e, ThoughtEvent) for e in ev2))
            self.assertIn("60%", session.status_line())
            self.assertTrue(p1.calls[0]["reset"])
            self.assertFalse(p1.calls[1]["reset"])

            # Ring 3 rename
            renamed = session_ops.rename(session, "Auth Refactor")
            self.assertEqual(renamed, "Auth Refactor")
            self.assertEqual(session.meta.title, "Auth Refactor")

            # Ring 3 fork creates independent locked Session linked by parent_id (zero provider coupling!)
            p_fork = _ScriptedProvider([("Forked reply", "Fork thought")])
            with session_ops.fork(store, session, "Alt Approach") as forked:
                fork_id = forked.session_id
                self.assertNotEqual(forked.session_id, session.session_id)
                self.assertEqual(forked.meta.parent_id, session.session_id)
                self.assertEqual(forked.meta.title, "Alt Approach")
                self.assertEqual(len(forked.transcript.items), len(session.transcript.items))

                parent_len_before = len(session.transcript.items)
                fork_engine = TurnEngine(session=forked, provider=p_fork, shell=shell)
                asyncio.run(_run_turn(fork_engine, "Fork-only prompt"))
                self.assertEqual(len(session.transcript.items), parent_len_before)

            # Ring 3 rewind (pure Ring 2 mutation) -> Ring 1 TurnEngine auto-closes & auto-resets provider!
            turns = session.list_user_turns()
            self.assertEqual(turns, [(1, "First prompt"), (2, "Second prompt")])
            rw = session_ops.rewind(session, 2)
            self.assertEqual(rw.rewound_prompt, "Second prompt")
            self.assertEqual(session.list_user_turns(), [(1, "First prompt")])

            closed_before = p1.closed_count
            asyncio.run(_run_turn(engine, "Replacement second prompt"))
            self.assertGreater(p1.closed_count, closed_before)
            self.assertTrue(p1.calls[-1]["reset"])
            user_contents = [i.content for i in p1.calls[-1]["items"] if isinstance(i, UserItem)]
            self.assertEqual(user_contents, ["First prompt", "Replacement second prompt"])

            # Ring 3 set_model (pure Ring 2 mutation) -> Ring 1 TurnEngine auto-switches & auto-resets provider!
            closed_before_model = p1.closed_count
            session_ops.set_model(session, "mock-frontier-2")
            asyncio.run(_run_turn(engine, "Prompt on new model"))
            self.assertGreater(p1.closed_count, closed_before_model)
            self.assertTrue(p1.calls[-1]["reset"])
            self.assertEqual(p1.calls[-1]["model"], "mock-frontier-2")
            self.assertEqual(session.meta.model, "mock-frontier-2")

            # Ring 2 store.list() finds both parent and fork.
            recent_ids = {s["session_id"] for s in store.list(limit=10)}
            self.assertTrue({session.session_id, fork_id}.issubset(recent_ids))
            parent_id = session.session_id

        with MemoryReader(self.home / "memory.db") as reader:
            s_rows = reader.query("SELECT session_id, parent_id, title FROM sessions WHERE source = 'btr'")
            by_id = {r[0]: (r[1], r[2]) for r in s_rows["rows"]}
            self.assertEqual(by_id[parent_id], ("", "Auth Refactor"))
            self.assertEqual(by_id[fork_id], (parent_id, "Alt Approach"))

            hits = reader.search("Second prompt")
            self.assertGreaterEqual(len(hits["hits"]), 1)
            rw_events = reader.query("SELECT COUNT(*) FROM events WHERE event_type = 'rewind'")
            self.assertEqual(rw_events["rows"], [[1]])
            fork_events = reader.query("SELECT COUNT(*) FROM events WHERE event_type = 'session_fork'")
            self.assertEqual(fork_events["rows"], [[1]])

    def test_repl_lazy_creation_zero_disk_and_db_on_quit(self) -> None:
        store = SessionStore(self.home)
        created_providers: list[_ScriptedProvider] = []

        def _factory(*, home: Path, config: Config, shell_name: str) -> Provider:
            p = _ScriptedProvider()
            created_providers.append(p)
            return p

        runtime = SessionRuntime.pending(
            store=store,
            config=Config(workdir=str(self.workdir)),
            provider_factory=_factory,
        )
        # Pre-prompt slash commands (/rename, /model, /thinking, /fork, /context, /quit) must NOT materialize anything!
        inputs = iter([
            "/rename Pre-Prompt Title",
            "/model gemini-4-carbon",
            "/thinking off",
            "/fork Should Fail Before First Prompt",
            "/context",
            "/quit",
        ])
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with (
            mock.patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
            mock.patch("btr.cli._setup_readline"),
            redirect_stdout(out_buf),
            redirect_stderr(err_buf),
        ):
            rc = _run_repl(runtime)

        self.assertEqual(rc, 0)
        err = err_buf.getvalue()
        self.assertIn("Renamed session", err)
        self.assertIn("nothing to fork yet", err)
        self.assertFalse(runtime.is_materialized)
        # Zero subdirectories created under sessions/ and zero memory.db rows!
        sessions_dir = self.home / "sessions"
        existing_session_dirs = [d for d in sessions_dir.iterdir()] if sessions_dir.is_dir() else []
        self.assertEqual(existing_session_dirs, [])
        self.assertFalse((self.home / "memory.db").exists())
        self.assertEqual(created_providers[0].cleanup_count, 1)

        # Also verify the full `cli_main(["--home", ...])` -> `/quit` path leaves zero dirs & zero DB rows.
        cli_home = self.root / "cli_lazy_home"
        with (
            mock.patch("builtins.input", return_value="/quit"),
            mock.patch("btr.cli._setup_readline"),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            rc_cli = cli_main(["--home", str(cli_home), "--workdir", str(self.workdir)])
        self.assertEqual(rc_cli, 0)
        cli_sessions = cli_home / "sessions"
        self.assertEqual([d for d in cli_sessions.iterdir()] if cli_sessions.is_dir() else [], [])
        self.assertFalse((cli_home / "memory.db").exists())

    def test_repl_pre_prompt_rename_persists_on_first_prompt(self) -> None:
        store = SessionStore(self.home)
        runtime = SessionRuntime.pending(
            store=store,
            config=Config(workdir=str(self.workdir)),
            provider=_ScriptedProvider([("Hello!", "Brief thought")]),
        )
        sid = runtime.session_id
        inputs = iter([
            "/rename Planned Feature",
            "Start implementing it",
            "/quit",
        ])
        with (
            mock.patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
            mock.patch("btr.cli._setup_readline"),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            rc = _run_repl(runtime)

        self.assertEqual(rc, 0)
        self.assertTrue((self.home / "sessions" / sid / ".state" / "meta.json").is_file())
        with MemoryReader(self.home / "memory.db") as reader:
            row = reader.query(f"SELECT title FROM sessions WHERE source = 'btr' AND session_id = '{sid}'")
            self.assertEqual(row["rows"], [["Planned Feature"]])

    def test_repl_slash_commands_end_to_end(self) -> None:
        store = SessionStore(self.home)
        provider = _ScriptedProvider([
            ("## Heading\n\nAnswer **one** with `code`.", "Initial thought"),
            ("Answer two.", "Second thought"),
        ])
        runtime = SessionRuntime.pending(
            store=store,
            config=Config(workdir=str(self.workdir)),
            provider=provider,
        )
        inputs = iter([
            "Prompt one",
            "/rename My Test Session",
            "/thinking off",
            "/thinking",
            "/context",
            "Prompt two",
            "/rewind 2",
            "/quit",
        ])
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with (
            mock.patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
            mock.patch("btr.cli._setup_readline"),
            redirect_stdout(out_buf),
            redirect_stderr(err_buf),
        ):
            rc = _run_repl(runtime)

        self.assertEqual(rc, 0)
        err = err_buf.getvalue()
        out = out_buf.getvalue()
        self.assertIn("btr ", err)
        self.assertIn("Initial thought", err)
        self.assertNotIn("Second thought", err)
        self.assertIn("Renamed session", err)
        self.assertIn("thinking: off", err)
        self.assertIn("Rewound before prompt #2", err)
        self.assertIn("Answer **one** with `code`.", out)

    def test_repl_fork_and_resume_picker_uses_injected_provider_factory(self) -> None:
        store = SessionStore(self.home)
        factory_calls = 0

        def _factory(*, home: Path, config: Config, shell_name: str) -> Provider:
            nonlocal factory_calls
            factory_calls += 1
            return _ScriptedProvider([(f"Reply {factory_calls}", f"Thought {factory_calls}")])

        runtime = SessionRuntime.pending(
            store=store,
            config=Config(workdir=str(self.workdir)),
            provider_factory=_factory,
        )
        orig_id = runtime.session_id
        inputs = iter([
            "Hello world",
            "/rename Parent Chat",
            "/fork Branch Chat",
            "/resume",
            "2",
            "/quit",
        ])
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with (
            mock.patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
            mock.patch("btr.cli._setup_readline"),
            redirect_stdout(out_buf),
            redirect_stderr(err_buf),
        ):
            rc = _run_repl(runtime)

        self.assertEqual(rc, 0)
        # Initial + /fork + /resume = 3 mock providers constructed via factory (zero real AgyProvider spawned!).
        self.assertEqual(factory_calls, 3)
        err = err_buf.getvalue()
        self.assertIn(f"Forked from {orig_id}", err)
        self.assertIn("Branch Chat", err)
        self.assertIn("Recent btr sessions:", err)
        self.assertIn("Recent context:", err)
        self.assertIn("you: Hello world", err)

    def test_provider_and_shell_registries_support_custom_backends(self) -> None:
        self.assertIn("agy", PROVIDER_REGISTRY)
        self.assertIn("copilot", PROVIDER_REGISTRY)
        self.assertIn("bash", SHELL_REGISTRY)
        self.assertIn("pwsh", SHELL_REGISTRY)

        custom_name = "test-custom-replay"
        custom_shell_name = "test-custom-shell"
        try:
            register_provider(
                custom_name,
                lambda *, home, config, shell_name: _ScriptedProvider([("replayed", "")]),
            )
            register_shell(custom_shell_name, lambda: PosixBashExecutor())

            self.assertEqual(resolve_provider_name(custom_name), custom_name)
            self.assertEqual(resolve_shell_name(custom_shell_name), custom_shell_name)

            prov = create_provider(
                custom_name,
                home=self.home,
                config=Config(workdir=str(self.workdir)),
                shell_name="bash -c",
            )
            self.assertIsInstance(prov, _ScriptedProvider)

            sh = create_shell(custom_shell_name, validate=False)
            self.assertIsInstance(sh, PosixBashExecutor)

            with self.assertRaises(ValueError):
                resolve_provider_name("does-not-exist")
            with self.assertRaises(ValueError):
                resolve_shell_name("does-not-exist")
        finally:
            PROVIDER_REGISTRY.pop(custom_name, None)
            SHELL_REGISTRY.pop(custom_shell_name, None)

    def test_architecture_layering_and_clean_boundaries(self) -> None:
        src_root = Path(__file__).resolve().parents[1] / "src" / "btr"
        # No Agent facade exists anymore.
        self.assertFalse((src_root / "agent.py").exists())

        # Ring 2 (session.py) and Ring 3 (session_ops.py) must NEVER import providers, shells, or engine.
        for mod_name in ("session.py", "session_ops.py"):
            tree = ast.parse((src_root / mod_name).read_text(encoding="utf-8"))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)
            for forbidden in ("providers", "shell", "engine", "registry", "runtime", "cli"):
                self.assertFalse(
                    any(m == forbidden or m.startswith(f"{forbidden}.") or f".{forbidden}" in m for m in imported),
                    msg=f"{mod_name} unexpectedly imports {forbidden}: {imported}",
                )

        # TurnEngine exposes strictly its 2 public verbs: run_turn and cancel.
        public_methods = {
            name for name, val in vars(TurnEngine).items() if not name.startswith("_") and callable(val)
        }
        self.assertEqual(public_methods, {"run_turn", "cancel"})

        # Zero legacy *_agy_* keys, zero raw SQL outside memory/, and zero cross-module private `_` imports!
        for py_file in src_root.rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            self.assertNotIn("agy_conversation_ids", text, msg=f"Legacy key found in {py_file}")
            self.assertNotIn("cleanup_agy_sessions", text, msg=f"Legacy key found in {py_file}")
            if py_file.parent.name != "memory":
                self.assertNotIn(".conn.execute", text, msg=f"Raw SQL outside memory/ in {py_file}")
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith("_") and not alias.name.startswith("__"),
                            msg=f"Cross-module private import {alias.name!r} in {py_file}",
                        )

    def test_runtime_spawn_fork_refuses_silent_default_provider_when_injected(self) -> None:
        store = SessionStore(self.home)
        p1 = _ScriptedProvider([("Reply 1", "Thought 1")])

        async def _drive() -> None:
            async with SessionRuntime.pending(
                store=store,
                config=Config(workdir=str(self.workdir)),
                provider=p1,
            ) as runtime:
                async for _ in runtime.run_turn("Seed turn"):
                    pass
                sessions_before = {d.name for d in (self.home / "sessions").iterdir()}

                # Forking without a provider or provider_factory must raise ValueError (and create no orphan dir!).
                with self.assertRaises(ValueError):
                    runtime.spawn_fork("Should Fail")
                sessions_after_err = {d.name for d in (self.home / "sessions").iterdir()}
                self.assertEqual(sessions_after_err, sessions_before)

                # Supplying an explicit provider override (or factory) succeeds cleanly without spawning AgyProvider!
                p2 = _ScriptedProvider([("Fork reply", "Fork thought")])
                async with runtime.spawn_fork("Explicit Provider Fork", provider=p2) as forked:
                    self.assertIs(forked.provider, p2)
                    self.assertEqual(forked.parent_id, runtime.session_id)
                    async for _ in forked.run_turn("Fork turn"):
                        pass
                self.assertEqual(len(p2.calls), 1)

        asyncio.run(_drive())


if __name__ == "__main__":
    unittest.main()
