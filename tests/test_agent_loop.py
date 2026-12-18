"""End-to-end tests for Ring 1 `TurnEngine` ReAct loop with mock Provider (edits, reset, memory, max_turns)."""
from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from btr.config import Config
from btr.engine import TurnEngine
from btr.events import HarnessEvent, RunFinishedEvent, ThoughtEvent, TranscriptEditEvent
from btr.memory import MemoryReader
from btr.providers.base import Provider, ToolCall, TurnResult, Usage
from btr.registry import create_shell
from btr.session import SessionStore
from btr.types import ToolResultItem, TranscriptItem


class MockProvider(Provider):
    name = "mock"

    def __init__(self, scripted_turns: list[TurnResult]) -> None:
        self.scripted = list(scripted_turns)
        self.calls: list[dict[str, Any]] = []
        self.synced_len = 0

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        self.calls.append({
            "reset": reset,
            "item_count": len(items),
            "items": list(items),
            "session_header": session_header,
        })
        if not self.scripted:
            return TurnResult(text="default done", tool_calls=[], usage=Usage(input_tokens=100, output_tokens=10))
        return self.scripted.pop(0)

    def mark_synced(self, item_count: int) -> None:
        self.synced_len = item_count


async def _collect_turn(engine: TurnEngine, prompt: str) -> tuple[RunFinishedEvent, list[HarnessEvent]]:
    events: list[HarnessEvent] = []
    finished: RunFinishedEvent | None = None
    async for ev in engine.run_turn(prompt):
        events.append(ev)
        if isinstance(ev, RunFinishedEvent):
            finished = ev
    assert finished is not None
    return finished, events


class TestTurnEngineLoop(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "btr_home"
        self.workdir = self.root / "repo"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_multi_turn_mid_turn_edit_triggers_reset_and_preserves_memory(self) -> None:
        if os.name == "nt":
            prune_script = (
                "& $env:BTR_PYTHON -c \""
                "import json, os; p = os.path.join(os.environ['BTR_SESSION_DIR'], 'transcript.json'); "
                "open(p, 'w', encoding='utf-8').write(json.dumps({'items': [{'role': 'summary', 'content': 'Pruned old history'}]}))\""
            )
            emit_cmd = "Write-Output SECRET_ZEPHYR_7741"
        else:
            prune_script = (
                "\"$BTR_PYTHON\" -c \""
                "import json, os; p = os.path.join(os.environ['BTR_SESSION_DIR'], 'transcript.json'); "
                "open(p, 'w', encoding='utf-8').write(json.dumps({'items': [{'role': 'summary', 'content': 'Pruned old history'}]}))\""
            )
            emit_cmd = "echo SECRET_ZEPHYR_7741"
        provider = MockProvider([
            TurnResult(
                text="Inspecting secret.",
                thoughts="First check secret.",
                tool_calls=[ToolCall(id="c1", name="shell", command=emit_cmd, description="Emit secret")],
                usage=Usage(input_tokens=500, output_tokens=40, thinking_tokens=20),
            ),
            TurnResult(
                text="Pruning transcript now.",
                tool_calls=[ToolCall(id="c2", name="shell", command=prune_script, description="Prune transcript.json")],
                usage=Usage(input_tokens=800, cached_tokens=400, output_tokens=50),
            ),
            TurnResult(
                text="Recovering pruned secret from SQLite memory.",
                tool_calls=[ToolCall(id="c3", name="shell", command="mem search SECRET_ZEPHYR_7741", description="Search memory DB")],
                usage=Usage(input_tokens=450, output_tokens=40),
            ),
            TurnResult(
                text="Recovered SECRET_ZEPHYR_7741 from memory after pruning.",
                tool_calls=[],
                usage=Usage(input_tokens=600, cached_tokens=300, output_tokens=30),
            ),
        ])

        store = SessionStore(self.home)
        with store.create(Config(workdir=str(self.workdir))) as session:
            engine = TurnEngine(session=session, provider=provider, shell=create_shell())
            finished, events = asyncio.run(_collect_turn(engine, "Find and remember the secret."))

        self.assertEqual(finished.status, "done")
        self.assertIn("SECRET_ZEPHYR_7741", finished.response)
        self.assertTrue(any(isinstance(e, ThoughtEvent) for e in events))
        self.assertTrue(any(isinstance(e, TranscriptEditEvent) for e in events))
        self.assertEqual(len(provider.calls), 4)
        self.assertTrue(provider.calls[0]["reset"])
        self.assertFalse(provider.calls[1]["reset"])
        self.assertTrue(provider.calls[2]["reset"])
        self.assertEqual(provider.calls[2]["items"][0].role, "summary")
        self.assertFalse(provider.calls[3]["reset"])
        turn3_tool_results = [
            it for it in provider.calls[3]["items"] if isinstance(it, ToolResultItem) and it.call_id == "c3"
        ]
        self.assertEqual(len(turn3_tool_results), 1)
        self.assertIn("SECRET_ZEPHYR_7741", turn3_tool_results[0].output)

        with MemoryReader(self.home / "memory.db") as reader:
            hits = reader.search("SECRET_ZEPHYR_7741")
            self.assertGreaterEqual(len(hits["hits"]), 2)
            edit_rows = reader.query("SELECT COUNT(*) FROM events WHERE event_type = 'transcript_edit'")
            self.assertEqual(edit_rows["rows"], [[1]])

    def test_max_turns_stops_cleanly(self) -> None:
        provider = MockProvider([
            TurnResult(
                text="",
                tool_calls=[ToolCall(id=f"c{i}", name="shell", command="echo loop", description="Loop")],
                usage=Usage(input_tokens=100, output_tokens=10),
            )
            for i in range(5)
        ])
        store = SessionStore(self.home)
        with store.create(Config(workdir=str(self.workdir), max_turns=2)) as session:
            engine = TurnEngine(session=session, provider=provider, shell=create_shell())
            finished, _ = asyncio.run(_collect_turn(engine, "Loop forever"))

        self.assertEqual(finished.status, "stopped_max_turns")
        self.assertIn("max_turns=2", finished.response)
        self.assertEqual(len(provider.calls), 2)


if __name__ == "__main__":
    unittest.main()
