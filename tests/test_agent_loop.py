"""End-to-end tests for Agent ReAct loop with mock Provider (edits, reset, memory, max_turns)."""
from __future__ import annotations

import os
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from btr.agent import Agent
from btr.memory import MemoryReader
from btr.providers.base import Provider, ToolCall, TurnResult, Usage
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


class TestAgentLoop(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "btr_home"
        self.workdir = self.root / "repo"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_multi_turn_mid_turn_edit_triggers_reset_and_preserves_memory(self) -> None:
        # Turn 1: run shell command that outputs a secret token
        # Turn 2: prune transcript.json mid-turn (dropping turn 1's output!)
        # Turn 3: query `mem search` via shell to recover the pruned secret token
        # Turn 4: final answer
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

        agent = Agent(workdir=self.workdir, home=self.home, provider=provider)
        try:
            status, reply = agent.submit("Find and remember the secret.")
        finally:
            agent.close()

        self.assertEqual(status, "done")
        self.assertIn("SECRET_ZEPHYR_7741", reply)
        self.assertEqual(len(provider.calls), 4)
        # Turn 1: initial reset=True
        self.assertTrue(provider.calls[0]["reset"])
        # Turn 2: no edit yet -> reset=False
        self.assertFalse(provider.calls[1]["reset"])
        # Turn 3: after mid-turn transcript edit in Turn 2 -> reset=True AND pruned summary present!
        self.assertTrue(provider.calls[2]["reset"])
        self.assertEqual(provider.calls[2]["items"][0].role, "summary")
        # Turn 4: no edit in Turn 3 -> reset=False, and Turn 3's mem search actually found the pruned secret!
        self.assertFalse(provider.calls[3]["reset"])
        turn3_tool_results = [
            it for it in provider.calls[3]["items"] if isinstance(it, ToolResultItem) and it.call_id == "c3"
        ]
        self.assertEqual(len(turn3_tool_results), 1)
        self.assertIn("SECRET_ZEPHYR_7741", turn3_tool_results[0].output)

        # Verify SQLite memory archived everything including thinking, transcript_edit, and pruned tool_result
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
        agent = Agent(workdir=self.workdir, home=self.home, max_turns=2, provider=provider)
        try:
            status, summary = agent.submit("Loop forever")
        finally:
            agent.close()

        self.assertEqual(status, "stopped_max_turns")
        self.assertIn("max_turns=2", summary)
        self.assertEqual(len(provider.calls), 2)


if __name__ == "__main__":
    unittest.main()
