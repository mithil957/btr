"""Tests for core session primitives: rename, fork, rewind, recent sessions, thoughts, and REPL commands."""
from __future__ import annotations

import io
import tempfile
import unittest
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

from btr.agent import Agent, list_recent_sessions
from btr.cli import _run_repl
from btr.memory import MemoryReader
from btr.providers.base import Provider, TurnResult, Usage
from btr.types import TranscriptItem, UserItem


class _ScriptedProvider(Provider):
    name = "mock"

    def __init__(self, replies: list[tuple[str, str]] | None = None) -> None:
        self.replies = list(replies or [])
        self.calls: list[dict[str, Any]] = []
        self.closed_count = 0

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        self.calls.append({"reset": reset, "items": list(items)})
        text, thought = self.replies.pop(0) if self.replies else ("ok", "brief thought")
        return TurnResult(
            text=text,
            thoughts=thought,
            tool_calls=[],
            usage=Usage(input_tokens=1000, cached_tokens=600, output_tokens=40, thinking_tokens=20),
            model="mock-frontier-1",
        )

    async def close(self) -> None:
        self.closed_count += 1


class TestSessionOps(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "btr_home"
        self.workdir = self.root / "repo"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_rename_fork_rewind_and_cache_meter(self) -> None:
        events_seen: list[str] = []
        p1 = _ScriptedProvider([
            ("First answer", "Thought 1"),
            ("Second answer", "Thought 2"),
            ("Third answer after rewind", "Thought 3"),
        ])
        agent = Agent(
            workdir=self.workdir,
            home=self.home,
            provider=p1,
            observer=lambda kind, data: events_seen.append(kind),
        )
        try:
            agent.submit("First prompt")
            agent.submit("Second prompt")

            # Thought observer fired and meter displays cache percentage (60%)
            self.assertIn("assistant_thought", events_seen)
            self.assertIn("60%", agent.status_line())

            # Rename
            renamed = agent.rename("Auth Refactor")
            self.assertEqual(renamed, "Auth Refactor")
            self.assertEqual(agent.meta["title"], "Auth Refactor")

            # Fork creates independent session linked by parent_id
            p_fork = _ScriptedProvider([("Forked reply", "Fork thought")])
            forked = agent.fork("Alt Approach", provider=p_fork)
            try:
                self.assertNotEqual(forked.session_id, agent.session_id)
                self.assertEqual(forked.meta["parent_id"], agent.session_id)
                self.assertEqual(forked.meta["title"], "Alt Approach")
                self.assertEqual(len(forked.transcript.items), len(agent.transcript.items))

                fork_len_before = len(agent.transcript.items)
                forked.submit("Fork-only prompt")
                # Parent transcript stays untouched
                self.assertEqual(len(agent.transcript.items), fork_len_before)
            finally:
                forked.close()

            # Rewind parent before prompt #2 (conversation-only; lossless in memory.db)
            turns = agent.list_user_turns()
            self.assertEqual(turns, [(1, "First prompt"), (2, "Second prompt")])
            rw = agent.rewind(2)
            self.assertEqual(rw["rewound_prompt"], "Second prompt")
            self.assertEqual(agent.list_user_turns(), [(1, "First prompt")])
            self.assertGreaterEqual(p1.closed_count, 1)

            # Next submit triggers reset=True because of rewind
            agent.submit("Replacement second prompt")
            self.assertTrue(p1.calls[-1]["reset"])
            user_contents = [i.content for i in p1.calls[-1]["items"] if isinstance(i, UserItem)]
            self.assertEqual(user_contents, ["First prompt", "Replacement second prompt"])

            # Recent sessions helper finds both parent and fork
            recent = list_recent_sessions(self.home, limit=10)
            recent_ids = {s["session_id"] for s in recent}
            self.assertTrue({agent.session_id, forked.session_id}.issubset(recent_ids))
        finally:
            agent.close()

        # Verify memory.db retained rename, parent_id lineage, rewind event, and pre-rewind prompt
        with MemoryReader(self.home / "memory.db") as reader:
            s_rows = reader.query("SELECT session_id, parent_id, title FROM sessions WHERE source = 'btr'")
            by_id = {r[0]: (r[1], r[2]) for r in s_rows["rows"]}
            self.assertEqual(by_id[agent.session_id], ("", "Auth Refactor"))
            self.assertEqual(by_id[forked.session_id], (agent.session_id, "Alt Approach"))

            # Pre-rewind "Second prompt" is STILL searchable in memory.db!
            hits = reader.search("Second prompt")
            self.assertGreaterEqual(len(hits["hits"]), 1)
            rw_events = reader.query("SELECT COUNT(*) FROM events WHERE event_type = 'rewind'")
            self.assertEqual(rw_events["rows"], [[1]])
            fork_events = reader.query("SELECT COUNT(*) FROM events WHERE event_type = 'session_fork'")
            self.assertEqual(fork_events["rows"], [[1]])

    def test_repl_slash_commands_end_to_end(self) -> None:
        provider = _ScriptedProvider([
            ("## Heading\n\nAnswer **one** with `code`.", "Initial thought"),
            ("Answer two.", "Second thought"),
        ])
        agent = Agent(workdir=self.workdir, home=self.home, provider=provider)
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
            rc = _run_repl(agent)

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

    def test_repl_fork_and_resume_picker(self) -> None:
        p = _ScriptedProvider([("Reply 1", "Thought 1")])
        agent = Agent(workdir=self.workdir, home=self.home, provider=p)
        orig_id = agent.session_id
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
            rc = _run_repl(agent)

        self.assertEqual(rc, 0)
        err = err_buf.getvalue()
        self.assertIn(f"Forked from {orig_id}", err)
        self.assertIn("Branch Chat", err)
        self.assertIn("Recent btr sessions:", err)
        self.assertIn("Recent context:", err)
        self.assertIn("you: Hello world", err)


if __name__ == "__main__":
    unittest.main()
