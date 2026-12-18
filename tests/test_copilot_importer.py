"""Tests for incremental GitHub Copilot CLI transcript backfill importer."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from btr.importers.copilot import import_copilot
from btr.memory import MemoryReader, MemoryStore


class TestCopilotImporter(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_path = self.root / "memory.db"
        self.cop_home = self.root / "copilot_home"
        self.state_dir = self.cop_home / "session-state"
        self.state_dir.mkdir(parents=True)

        # 1. Real user Copilot CLI session with user, reasoning, tool_call, tool_result, assistant
        s1 = self.state_dir / "11111111-2222-3333-4444-555555555555"
        s1.mkdir()
        (s1 / "workspace.yaml").write_text(
            "id: 11111111-2222-3333-4444-555555555555\n"
            "cwd: C:\\Users\\mithi\\proj\n"
            "name: PowerShell Migration\n"
            "repository: mithil957/btr\n"
            "branch: main\n"
            "created_at: 2026-12-17T04:20:07.997Z\n"
            "updated_at: 2026-12-17T04:22:05.204Z\n",
            encoding="utf-8",
        )
        self.s1_events = s1 / "events.jsonl"
        events = [
            {
                "type": "session.start",
                "timestamp": "2026-12-17T04:20:08Z",
                "data": {"sessionId": s1.name, "context": {"cwd": "C:\\Users\\mithi\\proj"}},
            },
            {
                "type": "session.auto_mode_resolved",
                "timestamp": "2026-12-17T04:20:09Z",
                "data": {"chosenModel": "mai-code-2-flash"},
            },
            {
                "type": "user.message",
                "timestamp": "2026-12-17T04:20:10Z",
                "data": {"content": "Check the SQLite FTS5 schema in btr."},
            },
            {
                "type": "session.tool_baseline",
                "timestamp": "2026-12-17T04:20:11Z",
                "data": {"surface": "responses:capi:none:agent=", "tools": [{"name": "powershell"}]},
            },
            {
                "type": "assistant.message",
                "timestamp": "2026-12-17T04:20:15Z",
                "data": {
                    "model": "mai-code-2-flash",
                    "reasoningText": "Let me inspect memory.py using view.",
                    "content": "Checking memory.py now.",
                    "toolRequests": [{"toolCallId": "tc-1", "name": "view", "arguments": {"path": "src/btr/memory.py"}}],
                },
            },
            {
                "type": "tool.execution_complete",
                "timestamp": "2026-12-17T04:20:16Z",
                "data": {
                    "toolCallId": "tc-1",
                    "toolName": "view",
                    "success": True,
                    "result": {"content": "CREATE VIRTUAL TABLE events_fts USING fts5(...)"},
                },
            },
            {
                "type": "assistant.message",
                "timestamp": "2026-12-17T04:20:20Z",
                "data": {
                    "model": "mai-code-2-flash",
                    "content": "The FTS5 schema uses external content synced via triggers.",
                    "toolRequests": [],
                },
            },
        ]
        self.s1_events.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

        # 2. Ephemeral btr-bare wrapper session (must be skipped and checkpointed!)
        s_wrap = self.state_dir / "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        s_wrap.mkdir()
        self.wrap_events = s_wrap / "events.jsonl"
        wrap_events = [
            {"type": "session.start", "timestamp": "2026-12-17T04:30:00Z", "data": {"sessionId": s_wrap.name}},
            {"type": "subagent.selected", "timestamp": "2026-12-17T04:30:01Z", "data": {"agentName": "btr-bare"}},
            {"type": "user.message", "timestamp": "2026-12-17T04:30:02Z", "data": {"content": "[SESSION CONTEXT]\nsession_id: btr-1"}},
            {"type": "assistant.message", "timestamp": "2026-12-17T04:30:03Z", "data": {"content": '{"message":"ok","tool_calls":[]}'}},
        ]
        self.wrap_events.write_text("\n".join(json.dumps(e) for e in wrap_events) + "\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_import_skips_btr_wrapper_and_is_incremental(self) -> None:
        sources = [("copilot-cli", self.cop_home)]
        with MemoryStore(self.db_path) as store:
            s1 = import_copilot(store, sources=sources)
            self.assertEqual(s1.sessions_seen, 2)
            self.assertEqual(s1.sessions_imported, 1)
            self.assertEqual(s1.sessions_skipped_btr_wrapper, 1)
            # user + thinking + assistant + tool_call + tool_result + assistant = 6 events
            self.assertEqual(s1.events_inserted, 6)

            cp1 = store.get_checkpoint(str(self.s1_events.resolve()))
            assert cp1 is not None
            self.assertEqual(cp1.byte_offset, self.s1_events.stat().st_size)
            self.assertEqual(cp1.next_seq, 6)

            wrap_cp = store.get_checkpoint(str(self.wrap_events.resolve()))
            assert wrap_cp is not None
            self.assertTrue(wrap_cp.skipped)

            # Second pass skips unchanged file and cached wrapper
            s2 = import_copilot(store, sources=sources)
            self.assertEqual(s2.sessions_imported, 0)
            self.assertEqual(s2.sessions_skipped_unchanged, 1)
            self.assertEqual(s2.sessions_skipped_btr_wrapper, 1)

            # Append a new user turn -> byte-offset resumes and inserts only 1 new event with seq=6
            with self.s1_events.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "user.message",
                            "timestamp": "2026-12-17T04:25:00Z",
                            "data": {"content": "Follow-up prompt about PowerShell executors"},
                        }
                    )
                    + "\n"
                )
            s3 = import_copilot(store, sources=sources)
            self.assertEqual(s3.sessions_imported, 1)
            self.assertEqual(s3.events_inserted, 1)
            cp3 = store.get_checkpoint(str(self.s1_events.resolve()))
            assert cp3 is not None
            self.assertEqual(cp3.next_seq, 7)

        with MemoryReader(self.db_path) as reader:
            sess = reader.query("SELECT session_id, source, title, model, cwd FROM sessions")
            self.assertEqual(len(sess["rows"]), 1)
            self.assertEqual(sess["rows"][0][1], "copilot-cli")
            self.assertEqual(sess["rows"][0][2], "PowerShell Migration")
            self.assertEqual(sess["rows"][0][3], "mai-code-2-flash")
            self.assertEqual(sess["rows"][0][4], "C:\\Users\\mithi\\proj")

            hits = reader.search("PowerShell executors")
            self.assertEqual(len(hits["hits"]), 1)
            self.assertEqual(hits["hits"][0]["source"], "copilot-cli")
            self.assertEqual(hits["hits"][0]["ts"], "2026-12-17T04:25:00.000Z")

    def test_over_98_tool_requests_never_collide(self) -> None:
        s_many = self.state_dir / "22222222-3333-4444-5555-666666666666"
        s_many.mkdir()
        reqs = [{"toolCallId": f"tc-{i}", "name": "shell", "arguments": {"cmd": f"echo {i}"}} for i in range(110)]
        events = [
            {
                "type": "assistant.message",
                "timestamp": "2026-12-17T05:00:00Z",
                "data": {"model": "mai-code-2-flash", "content": "Batching 110 calls.", "toolRequests": reqs},
            },
            {
                "type": "tool.execution_complete",
                "timestamp": "2026-12-17T05:00:05Z",
                "data": {"toolCallId": "tc-109", "toolName": "shell", "success": True, "result": {"content": "cop_110_canary"}},
            },
        ]
        (s_many / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

        with MemoryStore(self.db_path) as store:
            res = import_copilot(store, sources=[("copilot-cli", self.cop_home)])
            self.assertEqual(res.events_inserted, 6 + 112)

        with MemoryReader(self.db_path) as reader:
            hits = reader.search("cop_110_canary")
            self.assertEqual(len(hits["hits"]), 1)
            self.assertEqual(hits["hits"][0]["seq"], 111)


if __name__ == "__main__":
    unittest.main()
