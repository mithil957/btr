"""Tests for incremental GitHub Copilot CLI transcript backfill importer."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from btr.importers.base import (
    HEADER_HASH_BYTES,
    ImportSummary,
    SessionCandidate,
    SessionRecordMeta,
    import_jsonl_sessions,
)
from btr.importers.copilot import import_copilot
from btr.memory import MemoryReader, MemoryStore
from btr.types import EventRecord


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

    def test_small_file_under_4kb_resumes_incrementally_and_keeps_wrappers_skipped(self) -> None:
        small_path = (self.root / "small_session.jsonl").resolve()
        wrapper_path = (self.root / "small_wrapper.jsonl").resolve()

        calls: list[tuple[str, bool]] = []
        fed_ids: list[int] = []

        class _SpyParser:
            def __init__(self, cand: SessionCandidate, *, resuming: bool) -> None:
                self.cand = cand
                self.resuming = resuming
                self.is_wrapper = False
                calls.append((cand.session_id, resuming))

            def feed(self, obj: dict[str, Any], next_seq: int) -> list[EventRecord]:
                if obj.get("wrapper"):
                    self.is_wrapper = True
                    return []
                fed_ids.append(int(obj["id"]))
                return [
                    EventRecord(
                        session_id=self.cand.session_id,
                        seq=next_seq,
                        ts="2026-12-18T00:00:00.000Z",
                        source=self.cand.source,
                        event_type="user",
                        role="user",
                        content=f"msg-{obj['id']}",
                        payload_json="{}",
                    )
                ]

            def build_session_meta(self) -> SessionRecordMeta:
                return SessionRecordMeta(title="small-file-session" if not self.resuming else "")

        def _factory(cand: SessionCandidate, /, *, resuming: bool) -> _SpyParser:
            return _SpyParser(cand, resuming=resuming)

        small_path.write_text(json.dumps({"id": 1}) + "\n", encoding="utf-8")
        wrapper_path.write_text(json.dumps({"wrapper": True, "id": 1}) + "\n", encoding="utf-8")
        self.assertLess(small_path.stat().st_size, HEADER_HASH_BYTES)
        self.assertLess(wrapper_path.stat().st_size, HEADER_HASH_BYTES)

        cands = [
            SessionCandidate(source="test-src", session_id="small-1", path=small_path),
            SessionCandidate(source="test-src", session_id="wrap-1", path=wrapper_path),
        ]

        with MemoryStore(self.db_path) as store:
            # Run 1: initial import of both < 4 KB files.
            s1 = import_jsonl_sessions(store, candidates=cands, parser_factory=_factory, summary=ImportSummary())
            self.assertEqual(s1.sessions_imported, 1)
            self.assertEqual(s1.sessions_skipped_btr_wrapper, 1)
            self.assertEqual(calls, [("small-1", False), ("wrap-1", False)])
            self.assertEqual(fed_ids, [1])

            # Run 2: grow both files (still < 4 KB) -> small-1 resumes (resuming=True), wrap-1 stays skipped without parsing!
            with small_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": 2}) + "\n")
            with wrapper_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": 2, "more": "still small wrapper"}) + "\n")
            self.assertLess(small_path.stat().st_size, HEADER_HASH_BYTES)
            self.assertLess(wrapper_path.stat().st_size, HEADER_HASH_BYTES)

            calls.clear()
            fed_ids.clear()
            s2 = import_jsonl_sessions(store, candidates=cands, parser_factory=_factory, summary=ImportSummary())
            self.assertEqual(s2.sessions_imported, 1)
            self.assertEqual(s2.events_inserted, 1)
            self.assertEqual(s2.sessions_skipped_btr_wrapper, 1)
            self.assertEqual(calls, [("small-1", True)])
            self.assertEqual(fed_ids, [2])

            # Run 3: append complete line + incomplete trailing line (still < 4 KB) -> resumes cleanly.
            with small_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": 3}) + "\n" + '{"id": ')
            calls.clear()
            fed_ids.clear()
            s3 = import_jsonl_sessions(store, candidates=cands, parser_factory=_factory, summary=ImportSummary())
            self.assertEqual(s3.events_inserted, 1)
            self.assertEqual(calls, [("small-1", True)])
            self.assertEqual(fed_ids, [3])

            # Run 4: finish partial trailing line + grow wrapper past 4 KB -> both honor prefix invariant.
            with small_path.open("a", encoding="utf-8") as f:
                f.write("4}\n")
            with wrapper_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"pad": "x" * 5000}) + "\n")
            calls.clear()
            fed_ids.clear()
            s4 = import_jsonl_sessions(store, candidates=cands, parser_factory=_factory, summary=ImportSummary())
            self.assertEqual(s4.events_inserted, 1)
            self.assertEqual(s4.sessions_skipped_btr_wrapper, 1)
            self.assertEqual(calls, [("small-1", True)])
            self.assertEqual(fed_ids, [4])

            # Run 5: rewrite small_path prefix with different content of >= size -> detects rewrite (resuming=False).
            small_path.write_text(
                json.dumps({"id": 10, "rewritten": "different prefix content padding"}) + "\n",
                encoding="utf-8",
            )
            calls.clear()
            fed_ids.clear()
            import_jsonl_sessions(store, candidates=[cands[0]], parser_factory=_factory, summary=ImportSummary())
            self.assertEqual(calls, [("small-1", False)])
            self.assertEqual(fed_ids, [10])

    def test_copilot_incremental_resume_preserves_agent_name_and_fallback_title(self) -> None:
        s_agent = self.state_dir / "33333333-4444-5555-6666-777777777777"
        s_agent.mkdir()
        ws_yaml = s_agent / "workspace.yaml"
        # No `name:` in workspace.yaml -> fallback title comes from turn 1 user message.
        ws_yaml.write_text(
            "id: 33333333-4444-5555-6666-777777777777\n"
            "cwd: /Users/mithil/app\n"
            "repository: mithil957/app\n"
            "branch: main\n",
            encoding="utf-8",
        )
        ev_path = s_agent / "events.jsonl"
        initial_events = [
            {
                "type": "subagent.selected",
                "timestamp": "2026-12-18T01:00:00Z",
                "data": {"agentName": "planner"},
            },
            {
                "type": "user.message",
                "timestamp": "2026-12-18T01:00:01Z",
                "data": {"content": "Initial planning request"},
            },
        ]
        ev_path.write_text("\n".join(json.dumps(e) for e in initial_events) + "\n", encoding="utf-8")
        sources = [("copilot-cli", self.cop_home)]

        with MemoryStore(self.db_path) as store:
            import_copilot(store, sources=sources)
            row1 = store.get_session("33333333-4444-5555-6666-777777777777", source="copilot-cli")
            assert row1 is not None
            self.assertEqual(row1["title"], "Initial planning request")
            meta1 = json.loads(str(row1["meta_json"]))
            self.assertEqual(meta1["agent_name"], "planner")
            self.assertEqual(meta1["branch"], "main")

            # Append turn 2 without subagent.selected and update workspace.yaml branch.
            ws_yaml.write_text(
                "id: 33333333-4444-5555-6666-777777777777\n"
                "cwd: /Users/mithil/app\n"
                "repository: mithil957/app\n"
                "branch: feat/resume-meta\n",
                encoding="utf-8",
            )
            with ev_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "user.message",
                            "timestamp": "2026-12-18T01:05:00Z",
                            "data": {"content": "Follow-up prompt on turn 2"},
                        }
                    )
                    + "\n"
                )
            import_copilot(store, sources=sources)
            row2 = store.get_session("33333333-4444-5555-6666-777777777777", source="copilot-cli")
            assert row2 is not None
            # Title and agent_name preserved; updated branch merged in.
            self.assertEqual(row2["title"], "Initial planning request")
            meta2 = json.loads(str(row2["meta_json"]))
            self.assertEqual(meta2["agent_name"], "planner")
            self.assertEqual(meta2["branch"], "feat/resume-meta")
            self.assertEqual(meta2["repository"], "mithil957/app")

            # A later subagent.selected on resume still updates agent_name cleanly.
            with ev_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "subagent.selected",
                            "timestamp": "2026-12-18T01:10:00Z",
                            "data": {"agentName": "reviewer"},
                        }
                    )
                    + "\n"
                    + json.dumps(
                        {
                            "type": "user.message",
                            "timestamp": "2026-12-18T01:10:01Z",
                            "data": {"content": "Review the diff"},
                        }
                    )
                    + "\n"
                )
            import_copilot(store, sources=sources)
            row3 = store.get_session("33333333-4444-5555-6666-777777777777", source="copilot-cli")
            assert row3 is not None
            meta3 = json.loads(str(row3["meta_json"]))
            self.assertEqual(meta3["agent_name"], "reviewer")
            self.assertEqual(row3["title"], "Initial planning request")


if __name__ == "__main__":
    unittest.main()
