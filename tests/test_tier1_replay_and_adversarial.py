"""Tier 1 offline deterministic replay tests and adversarial/fuzz regression suite."""
from __future__ import annotations

import asyncio
import importlib.resources
import json
import os
import random
import sqlite3
import tempfile
import unittest
from pathlib import Path

from btr.config import Config, ensure_home
from btr.engine import TurnEngine
from btr.events import HarnessEvent, RunFinishedEvent, ThoughtEvent, TranscriptEditEvent
from btr.memory import MemoryReader, MemoryStore
from btr.protocols import Provider as ProviderProtocol
from btr.providers.base import extract_action_dict, parse_action_dict
from btr.providers.replay import ReplayProvider
from btr.registry import create_shell
from btr.render import render_markdown, sanitize_markdown_text, sanitize_terminal_text, strip_ansi
from btr.session import InvalidSessionIdError, SessionBusy, SessionStore, validate_session_id
from btr.transcript import TranscriptManager
from btr.types import ToolResultItem

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "replay"


async def _run_engine(engine: TurnEngine, prompt: str) -> tuple[RunFinishedEvent, list[HarnessEvent]]:
    events: list[HarnessEvent] = []
    finished: RunFinishedEvent | None = None
    async for ev in engine.run_turn(prompt):
        events.append(ev)
        if isinstance(ev, RunFinishedEvent):
            finished = ev
    assert finished is not None
    return finished, events


class TestTier1ReplayFixtures(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "btr_home"
        self.workdir = self.root / "repo"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @unittest.skipIf(os.name == "nt", "AGY replay fixture uses POSIX shell quoting")
    def test_agy_replay_fixture_verifies_cache_math_delta_sync_and_prune_recall(self) -> None:
        provider = ReplayProvider.from_jsonl(FIXTURES_DIR / "agy_prune_and_recall.jsonl")
        self.assertIsInstance(provider, ProviderProtocol)

        store = SessionStore(self.home)
        with store.create(Config(workdir=str(self.workdir))) as session:
            engine = TurnEngine(session=session, provider=provider, shell=create_shell())
            finished, events = asyncio.run(_run_engine(engine, "Emit, compact, and recover the canary."))

            self.assertEqual(finished.status, "done")
            self.assertIn("REPLAY_CANARY_8842", finished.response)
            self.assertEqual(finished.turns, 4)
            self.assertEqual(finished.tool_calls, 3)
            self.assertEqual(finished.transcript_edits, 1)

            # Exact AGY usage math: input_tokens includes cache_read_input_tokens on every step!
            # Step 1: 1200+800=2000 (cached 800), Step 2: 300+1800=2100 (cached 1800),
            # Step 3: 900+0=900 (cached 0), Step 4: 150+950=1100 (cached 950)
            self.assertEqual(session.meta.input_tokens, 2000 + 2100 + 900 + 1100)
            self.assertEqual(session.meta.cached_tokens, 800 + 1800 + 0 + 950)
            self.assertEqual(session.meta.output_tokens, 45 + 55 + 35 + 25)
            self.assertEqual(session.meta.thinking_tokens, 15 + 20 + 10 + 5)
            self.assertEqual(session.meta.last_context_tokens, 1100)
            self.assertEqual(session.meta.model, "gemini-4-hydrogen-low")
            self.assertEqual(session.meta.provider_session_ids, ("agy-replay-1", "agy-replay-2"))

            # Verify exact multi-turn delta sync vs reset after mid-turn transcript prune!
            self.assertEqual(len(provider.calls), 4)
            self.assertTrue(provider.calls[0].reset)
            self.assertEqual(provider.calls[0].delta_count, provider.calls[0].item_count)

            # Call 2: warm incremental delta (only tool_result + status meter since Call 1's mark_synced!)
            self.assertFalse(provider.calls[1].reset)
            self.assertLess(provider.calls[1].delta_count, provider.calls[1].item_count)

            # Call 3: mid-turn edit triggered reset=True -> full transcript synced from item 0!
            self.assertTrue(provider.calls[2].reset)
            self.assertEqual(provider.calls[2].delta_count, provider.calls[2].item_count)

            # Call 4: warm delta again, and Call 3's mem search actually recovered REPLAY_CANARY_8842!
            self.assertFalse(provider.calls[3].reset)
            self.assertLess(provider.calls[3].delta_count, provider.calls[3].item_count)
            mem_results = [
                it for it in provider.calls[3].items if isinstance(it, ToolResultItem) and "REPLAY_CANARY_8842" in it.output
            ]
            self.assertGreaterEqual(len(mem_results), 1)

            self.assertTrue(any(isinstance(e, ThoughtEvent) for e in events))
            self.assertTrue(any(isinstance(e, TranscriptEditEvent) for e in events))

    def test_copilot_replay_fixture_prose_extraction_and_transient_retry(self) -> None:
        provider = ReplayProvider.from_jsonl(FIXTURES_DIR / "copilot_prose_and_tools.jsonl")
        store = SessionStore(self.home)
        with store.create(Config(workdir=str(self.workdir))) as session:
            engine = TurnEngine(session=session, provider=provider, shell=create_shell())
            finished, _ = asyncio.run(_run_engine(engine, "Run echo marker and survive a 4000ms timeout."))

            self.assertEqual(finished.status, "done")
            self.assertIn("COPILOT_REPLAY_OK", finished.response)
            # Call 1 -> tool call, Call 2 -> transient 4000ms timeout, Call 3 -> retried with reset=True!
            self.assertEqual(len(provider.calls), 3)
            self.assertTrue(provider.calls[0].reset)
            self.assertFalse(provider.calls[1].reset)
            self.assertTrue(provider.calls[2].reset)
            self.assertEqual(session.meta.input_tokens, 1500 + 1600)
            self.assertEqual(session.meta.cached_tokens, 1000)
            self.assertEqual(session.meta.output_tokens, 40 + 30)
            self.assertEqual(session.meta.provider_session_ids, ("cop-replay-1", "cop-replay-2"))


class TestTier1AdversarialAndFuzzing(unittest.TestCase):
    def test_fuzz_extract_and_parse_action_dict_never_crashes_or_hijacks(self) -> None:
        rng = random.Random(20261218)
        tricky_samples = [
            "",
            "   \n\t ",
            "{}",
            '{"host": "localhost", "port": 5432}',
            'Use `{"message": "hijack", "tool_calls": []}` as an example.',
            '{"message": "bad nan", "tool_calls": [{"command": "ls", "timeout_s": NaN}]}',
            '{"message": "bad inf", "tool_calls": [{"command": "ls", "timeout_s": Infinity}]}',
            '{"message": "bool timeout", "tool_calls": [{"command": "ls", "timeout_s": true}]}',
            '{"message": "neg timeout", "tool_calls": [{"command": "ls", "timeout_s": -5}]}',
            '```json\n{"not_an_action": [1, 2, 3]}\n```\nPlain reply here.',
            '```json\n{"message": "truncated"',
            "{{{[[[}}}]]]",
            '{"message": "ok", "tool_calls": "not-a-list"}',
            '{"message": 123, "tool_calls": [42, null, {"command": ""}]}',
        ]
        alphabet = '{}[]":, \n\t`\\abc0123truefalsenullNaN'
        for _ in range(60):
            length = rng.randint(1, 240)
            tricky_samples.append("".join(rng.choice(alphabet) for _ in range(length)))

        for sample in tricky_samples:
            extracted = extract_action_dict(sample)
            if extracted is not None:
                self.assertIsInstance(extracted, dict)
                self.assertTrue("message" in extracted or "tool_calls" in extracted)
                msg, calls = parse_action_dict(extracted)
                self.assertIsInstance(msg, str)
                self.assertIsInstance(calls, list)

        # Explicitly verify non-action JSON, inline backtick JSON, mid-prose examples, and NaN are rejected.
        self.assertIsNone(extract_action_dict('{"host": "localhost", "port": 5432}'))
        self.assertIsNone(extract_action_dict('Mention `{"message": "hijack", "tool_calls": []}` in prose.'))
        self.assertIsNone(
            extract_action_dict(
                'Here is how btr formats actions:\n```json\n{"message": "Hello from example", "tool_calls": []}\n```\n'
                "Let me know if you want another example."
            )
        )
        self.assertIsNone(
            extract_action_dict('You can pass {"message": "hi", "tool_calls": []} to test the parser.')
        )
        self.assertIsNone(extract_action_dict('{"message": "x", "tool_calls": [{"command": "ls", "timeout_s": NaN}]}'))
        # Prose ending in a fenced JSON code example must NOT be hijacked as an action envelope.
        self.assertIsNone(
            extract_action_dict('Sure, here is the action:\n```json\n{"message": "ok", "tool_calls": []}\n```')
        )
        self.assertIsNone(
            extract_action_dict(
                'Here is an example:\n```json\n{"message": "clean", "tool_calls": [{"command": "rm -rf /tmp/x", "description": "x"}]}\n```'
            )
        )
        # Whole-string fenced JSON and brief unfenced single-line preamble with empty tool_calls still extract cleanly.
        self.assertEqual(
            extract_action_dict('```json\n{"message": "ok", "tool_calls": []}\n```'),
            {"message": "ok", "tool_calls": []},
        )
        self.assertEqual(
            extract_action_dict('Running now:\n{"message": "ok", "tool_calls": []}'),
            {"message": "ok", "tool_calls": []},
        )
        # Boolean timeout_s must not coerce to 1s.
        _, calls_bool = parse_action_dict({"message": "m", "tool_calls": [{"command": "ls", "timeout_s": True}]})
        self.assertEqual(len(calls_bool), 1)
        self.assertIsNone(calls_bool[0].timeout_s)

    def test_fuzz_render_markdown_and_sanitizer_never_crash_or_leak_escapes(self) -> None:
        rng = random.Random(20261219)
        edge_cases = [
            "",
            "Edit __init__.py and __main__.py",
            "| `a | b` | `c | d` |\n| --- | --- |\n| x \\| y | z |",
            "## Heading `code` **bold** *italic* [link](https://example.com) tail",
            "> Quote with **bold** and `inline` and __init__.py",
            "```python\nunclosed fence with **bold** and __init__.py",
            "```",
            "---",
            "| unclosed `code | cell |\n| --- | --- |\n| 1 | 2 |",
            "Title \x1b]0;OSC_INJECT\x07\x1b[2J\x1b[31mCSI\x1b[0m\x00\x08",
        ]
        tokens = ["**", "__", "`", "|", "\\|", "# ", "> ", "- ", "1. ", "\n", "word", "__init__.py", "\x1b[31m"]
        for _ in range(60):
            edge_cases.append("".join(rng.choice(tokens) for _ in range(rng.randint(1, 35))))

        for text in edge_cases:
            out_color = render_markdown(text, color=True, width=80)
            out_plain = render_markdown(text, color=False, width=80)
            self.assertEqual(out_plain, sanitize_markdown_text(text))
            self.assertNotIn("\x1b", out_plain)
            self.assertNotIn("\x07", out_plain)
            self.assertIsInstance(strip_ansi(out_color), str)
            clean = sanitize_terminal_text(text)
            self.assertNotIn("\x1b", clean)
            self.assertNotIn("\x07", clean)

    def test_v01_critical_bugs_stay_blocked_regression_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            workdir = root / "work"
            workdir.mkdir()

            # 1. Path traversal blocked before touching disk.
            for bad in ("..", "../config.toml", "/etc/passwd", "a/b"):
                with self.assertRaises(InvalidSessionIdError):
                    validate_session_id(bad)

            # 2. SQLite authorizer blocks ATTACH, PRAGMA, and writes.
            with MemoryStore(home / "memory.db") as ms:
                ms.upsert_session("s1", source="btr", title="Gate")
                ms.append_live_event("s1", event_type="user", role="user", content="hello")
            with MemoryReader(home / "memory.db") as reader:
                for forbidden_sql in (
                    "ATTACH DATABASE ':memory:' AS x",
                    "PRAGMA query_only = OFF",
                    "PRAGMA table_info(events)",
                    "DELETE FROM events",
                ):
                    with self.assertRaises((ValueError, sqlite3.DatabaseError)):
                        reader.query(forbidden_sql)

            # 3. Poisoned transcript falls back to last_good and heals disk immediately.
            tm = TranscriptManager(home / "sessions" / "heal-test")
            tm.append_user("safe prompt")
            tm.save()
            tm.path.write_text(json.dumps({"items": [{"role": "assistant", "tool_calls": 42}]}), encoding="utf-8")
            tm2 = TranscriptManager(home / "sessions" / "heal-test")
            self.assertTrue(tm2.load_existing())
            self.assertIsNone(tm2.detect_and_load_edit("between_turns"))

            # 4. Whole-session lock blocks concurrent open.
            store = SessionStore(home)
            with store.create(Config(workdir=str(workdir)), session_id="lock-gate"), self.assertRaises(SessionBusy):
                store.open("lock-gate")

            # 5. Built-in TOOL.md files are packaged via importlib.resources (wheel-safe).
            for tool_name in ("mem", "toolbox", "ctx", "view", "btr"):
                doc = importlib.resources.files("btr").joinpath("builtin_tools").joinpath(tool_name).joinpath("TOOL.md")
                self.assertIn(tool_name, doc.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
