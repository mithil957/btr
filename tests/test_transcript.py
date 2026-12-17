"""Tests for editable transcript detection, mid-turn tail merge, rollback, and repair."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from btr.transcript import TranscriptManager, serialize_items


class TestTranscript(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.session_dir = Path(self.tmp.name) / "sess1"
        self.tm = TranscriptManager(self.session_dir)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_mid_turn_edit_preserves_in_memory_tail(self) -> None:
        self.tm.append_user("Old long prompt 1")
        self.tm.append_assistant("Old long answer 1")
        self.tm.save()  # saved_len = 2

        # Mid-turn in-memory additions (not yet saved to disk)
        self.tm.append_assistant("Pruning context", [{"id": "c1", "name": "shell", "command": "prune", "description": "Prune"}])
        self.tm.append_tool_result("c1", command="prune", exit_code=0, output="pruned")

        # Simulate the model rewriting transcript.json via shell during c1
        self.tm.path.write_text(
            json.dumps({"items": [{"role": "summary", "content": "Short summary of turn 1"}]}),
            encoding="utf-8",
        )

        ev = self.tm.detect_and_load_edit("mid_turn")
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertTrue(ev.ok)
        self.assertEqual(ev.items_before, 2)
        self.assertEqual(ev.items_after, 1)
        self.assertEqual(ev.tail_kept, 2)
        self.assertEqual(len(self.tm.items), 3)
        self.assertEqual(self.tm.items[0]["role"], "summary")
        self.assertEqual(self.tm.items[1]["role"], "assistant")
        self.assertEqual(self.tm.items[2]["role"], "tool")
        self.assertTrue(self.tm.edited_pending)

    def test_invalid_json_edit_keeps_prior_items(self) -> None:
        self.tm.append_user("hello")
        self.tm.save()
        self.tm.path.write_text("{not valid json", encoding="utf-8")

        ev = self.tm.detect_and_load_edit("before_call")
        assert ev is not None
        self.assertFalse(ev.ok)
        self.assertEqual(len(self.tm.items), 1)
        # Re-checking unchanged corrupt file doesn't spam again
        self.assertIsNone(self.tm.detect_and_load_edit("before_call"))

    def test_rollback_to_last_good(self) -> None:
        self.tm.append_user("good turn")
        self.tm.save()
        self.tm.path.write_text(json.dumps({"items": [{"role": "user", "content": "bad edit"}]}), encoding="utf-8")
        ev = self.tm.detect_and_load_edit("before_call")
        assert ev is not None and ev.ok
        self.tm.save()  # edited_pending=True, so last_good is NOT overwritten
        self.assertTrue(self.tm.rollback_to_last_good())
        self.assertEqual(len(self.tm.items), 1)
        self.assertEqual(self.tm.items[0]["content"], "good turn")

    def test_repair_open_calls_and_serialize(self) -> None:
        self.tm.append_assistant("running", [{"id": "c9", "name": "shell", "command": "sleep 99", "description": "Sleep"}])
        repaired = self.tm.repair_open_calls("[interrupted]")
        self.assertEqual(repaired, 1)
        self.assertEqual(self.tm.open_tool_calls(), [])
        text = serialize_items(self.tm.items)
        self.assertIn("[TOOL_CALL id=c9]", text)
        self.assertIn("[TOOL_RESULT call_id=c9 exit=-1]", text)


if __name__ == "__main__":
    unittest.main()
