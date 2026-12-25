"""Tests for incremental AGY transcript backfill importer."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from btr.memory import MemoryReader, MemoryStore
from btr_extras.importers.agy import _extract_user_text, _parse_workspace_cwd, import_agy


class TestAgyImporter(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_path = self.root / "memory.db"
        self.agy_dir = self.root / "fake_agy_cli"
        self.agy_dir.mkdir()

        # Build minimal fixture conversation_summaries.db
        sdb = sqlite3.connect(str(self.agy_dir / "conversation_summaries.db"))
        sdb.execute(
            """
            CREATE TABLE conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                title TEXT,
                preview TEXT,
                step_count INTEGER,
                last_modified_time TEXT,
                workspace_uris TEXT,
                project_id TEXT,
                agent_name TEXT,
                parent_conversation_id TEXT,
                last_user_input_time TEXT
            )
            """
        )
        sdb.execute(
            "INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                "conv-real-1",
                "Refactor parser",
                "Please refactor",
                6,
                "2026-12-16T10:00:00Z",
                '["file:///Users/mithil/myproj"]',
                "proj-1",
                "",
                "",
                "2026-12-16T09:59:00Z",
            ),
        )
        sdb.execute(
            "INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                "conv-wrapper-1",
                "btr internal",
                "wrapper",
                2,
                "2026-12-16T10:05:00Z",
                '["file:///Users/mithil/.btr/agy-runtime"]',
                "",
                "btr-bare",
                "",
                "2026-12-16T10:05:00Z",
            ),
        )
        sdb.commit()
        sdb.close()

        # Write all 6 AGY step types into conv-real-1's transcript_full.jsonl
        logs1 = self.agy_dir / "brain" / "conv-real-1" / ".system_generated" / "logs"
        logs1.mkdir(parents=True)
        steps = [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "created_at": "2026-12-16T09:59:00Z",
                "content": "<USER_REQUEST>\nFix the tokenizer edge case\n</USER_REQUEST>\n<ADDITIONAL_METADATA>x</ADDITIONAL_METADATA>",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-12-16T09:59:05Z",
                "model": "gemini-4-neon-xhigh",
                "thinking": "Let me inspect lexer.py first.",
                "content": "Checking lexer.py now.",
                "tool_calls": [{"name": "read_file", "args": {"Path": "/Users/mithil/myproj/lexer.py"}}],
                "input_tokens": 500,
                "output_tokens": 80,
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-16T09:59:06Z",
                "content": "def tokenize(s): return s.split()",
                "exit_code": 0,
            },
            {
                "step_index": 3,
                "source": "SYSTEM",
                "type": "SYSTEM_MESSAGE",
                "status": "DONE",
                "created_at": "2026-12-16T09:59:07Z",
                "content": "Background task finished.",
            },
            {
                "step_index": 4,
                "source": "SYSTEM",
                "type": "CHECKPOINT",
                "status": "DONE",
                "created_at": "2026-12-16T09:59:08Z",
                "content": "Summary checkpoint text.",
            },
            {
                "step_index": 5,
                "source": "SYSTEM",
                "type": "ERROR_MESSAGE",
                "status": "DONE",
                "created_at": "2026-12-16T09:59:09Z",
                "error": "Transient timeout warning",
            },
            {
                # Simulated /rewind reusing step_index=0 — must be preserved losslessly!
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "created_at": "2026-12-16T09:59:15Z",
                "content": "<USER_REQUEST>\nRewound prompt with alternate approach\n</USER_REQUEST>",
            },
        ]
        self.real_transcript = logs1 / "transcript_full.jsonl"
        self.real_transcript.write_text(
            "\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8"
        )

        # Write wrapper conversation that must be skipped
        logs2 = self.agy_dir / "brain" / "conv-wrapper-1" / ".system_generated" / "logs"
        logs2.mkdir(parents=True)
        self.wrap_transcript = logs2 / "transcript_full.jsonl"
        self.wrap_transcript.write_text(
            json.dumps({"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "internal"}) + "\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_imports_all_step_types_skips_wrapper_and_is_idempotent(self) -> None:
        with MemoryStore(self.db_path) as store:
            dry = import_agy(store, sources=[("agy-cli", self.agy_dir)], dry_run=True)
            self.assertEqual(dry.sessions_seen, 2)
            self.assertEqual(dry.sessions_skipped_btr_wrapper, 1)
            self.assertEqual(dry.sessions_imported, 1)
            self.assertEqual(dry.events_inserted, 9)  # 7 lines, step 1 emits thinking + assistant + tool_call

            res1 = import_agy(store, sources=[("agy-cli", self.agy_dir)])
            self.assertEqual(res1.sessions_imported, 1)
            self.assertEqual(res1.sessions_skipped_btr_wrapper, 1)
            self.assertEqual(res1.events_inserted, 9)

            # Second run with unchanged files skips via checkpoint (including skipped wrapper!).
            res2 = import_agy(store, sources=[("agy-cli", self.agy_dir)])
            self.assertEqual(res2.sessions_imported, 0)
            self.assertEqual(res2.sessions_skipped_unchanged, 1)
            self.assertEqual(res2.sessions_skipped_btr_wrapper, 1)
            self.assertEqual(res2.events_inserted, 0)

            wrap_cp = store.get_checkpoint(str(self.wrap_transcript.resolve()))
            self.assertIsNotNone(wrap_cp)
            assert wrap_cp is not None
            self.assertTrue(wrap_cp.skipped)

            # Force re-run is still idempotent (0 duplicate inserts)
            res3 = import_agy(store, sources=[("agy-cli", self.agy_dir)], force=True)
            self.assertEqual(res3.events_inserted, 0)

        with MemoryReader(self.db_path) as reader:
            info = reader.describe()
            self.assertEqual(info["sessions_count"], 1)
            self.assertEqual(info["events_count"], 9)
            hits = reader.search("tokenizer")
            self.assertEqual(len(hits["hits"]), 1)
            self.assertEqual(hits["hits"][0]["event_type"], "user")
            self.assertNotIn("<USER_REQUEST>", hits["hits"][0]["snippet"])

            rewound = reader.search("Rewound")
            self.assertEqual(len(rewound["hits"]), 1)

            tool_hits = reader.search("tokenize")
            self.assertEqual(len(tool_hits["hits"]), 1)
            self.assertEqual(tool_hits["hits"][0]["event_type"], "tool_result")

    def test_windows_uri_and_nested_user_request_tag(self) -> None:
        self.assertEqual(_parse_workspace_cwd("file:///C:/Users/mithil/proj"), "C:/Users/mithil/proj")
        self.assertEqual(_parse_workspace_cwd('["file:///D:/My%20Work/btr"]'), "D:/My Work/btr")
        self.assertEqual(_parse_workspace_cwd("file:///Users/mithil/myproj"), "/Users/mithil/myproj")
        self.assertEqual(
            _extract_user_text(
                "<USER_REQUEST>\nFix why </USER_REQUEST> truncates prompts!\n</USER_REQUEST>\n"
                "<ADDITIONAL_METADATA>ignored</ADDITIONAL_METADATA>"
            ),
            "Fix why </USER_REQUEST> truncates prompts!",
        )

    def test_wrapper_after_system_message_skipped_and_checkpointed(self) -> None:
        logs = self.agy_dir / "brain" / "conv-sneaky-wrapper" / ".system_generated" / "logs"
        logs.mkdir(parents=True)
        path = logs / "transcript_full.jsonl"
        lines = [
            "",  # blank line 0
            json.dumps({"step_index": 0, "type": "SYSTEM_MESSAGE", "content": "init"}),
            json.dumps(
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "content": "<USER_REQUEST>\n[SESSION CONTEXT]\nsession_id: btr-42\n</USER_REQUEST>",
                }
            ),
            json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "content": "wrapped"}),
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with MemoryStore(self.db_path) as store:
            res = import_agy(store, sources=[("agy-cli", self.agy_dir)])
            self.assertEqual(res.sessions_skipped_btr_wrapper, 2)
            cp = store.get_checkpoint(str(path.resolve()))
            self.assertIsNotNone(cp)
            assert cp is not None
            self.assertTrue(cp.skipped)
            self.assertIsNone(store.get_session("conv-sneaky-wrapper", source="agy-cli"))

    def test_over_98_tool_calls_and_byte_offset_incremental_resume(self) -> None:
        logs = self.agy_dir / "brain" / "conv-many-tools" / ".system_generated" / "logs"
        logs.mkdir(parents=True)
        path = logs / "transcript_full.jsonl"
        many_calls = [{"name": "run_command", "args": {"cmd": f"echo {i}"}} for i in range(110)]
        initial_steps = [
            {
                "step_index": 0,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-16T11:00:00Z",
                "content": "Running 110 commands.",
                "tool_calls": many_calls,
            },
            {
                "step_index": 1,
                "type": "GENERIC",
                "created_at": "2026-12-16T11:00:05Z",
                "content": "after_110_tools_result_canary",
            },
        ]
        path.write_text("\n".join(json.dumps(s) for s in initial_steps) + "\n", encoding="utf-8")
        initial_size = path.stat().st_size

        with MemoryStore(self.db_path) as store:
            res1 = import_agy(store, sources=[("agy-cli", self.agy_dir)])
            # conv-real-1 (9) + conv-many-tools (1 assistant + 110 tool_calls + 1 tool_result = 112)
            self.assertEqual(res1.events_inserted, 9 + 112)
            cp1 = store.get_checkpoint(str(path.resolve()))
            assert cp1 is not None
            self.assertEqual(cp1.byte_offset, initial_size)
            self.assertEqual(cp1.next_seq, 112)

            # Append 1 complete line + 1 partial incomplete JSON line (simulating live writer).
            extra_complete = json.dumps(
                {
                    "step_index": 2,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-16T11:01:00Z",
                    "content": "<USER_REQUEST>\nincremental_resume_canary_1\n</USER_REQUEST>",
                }
            )
            partial_prefix = '{"step_index": 3, "type": "USER_INPUT", "content": "incomp'
            with path.open("a", encoding="utf-8") as f:
                f.write(extra_complete + "\n" + partial_prefix)

            res2 = import_agy(store, sources=[("agy-cli", self.agy_dir)])
            self.assertEqual(res2.events_inserted, 1)
            cp2 = store.get_checkpoint(str(path.resolve()))
            assert cp2 is not None
            self.assertEqual(cp2.next_seq, 113)
            self.assertEqual(cp2.byte_offset, initial_size + len((extra_complete + "\n").encode("utf-8")))

            # Finish writing the partial line and import again -> picks up exactly that 1 event!
            with path.open("a", encoding="utf-8") as f:
                f.write('lete_line_finished_canary"}\n')
            res3 = import_agy(store, sources=[("agy-cli", self.agy_dir)])
            self.assertEqual(res3.events_inserted, 1)

        with MemoryReader(self.db_path) as reader:
            self.assertEqual(len(reader.search("after_110_tools_result_canary")["hits"]), 1)
            self.assertEqual(len(reader.search("incremental_resume_canary_1")["hits"]), 1)
            self.assertEqual(len(reader.search("incomplete_line_finished_canary")["hits"]), 1)

    def test_agy_incremental_resume_preserves_fallback_title(self) -> None:
        logs = self.agy_dir / "brain" / "conv-fallback-title" / ".system_generated" / "logs"
        logs.mkdir(parents=True)
        path = logs / "transcript_full.jsonl"
        turn1 = {
            "step_index": 0,
            "type": "USER_INPUT",
            "created_at": "2026-12-18T02:00:00Z",
            "content": "<USER_REQUEST>\nOriginal AGY first turn title\n</USER_REQUEST>",
        }
        path.write_text(json.dumps(turn1) + "\n", encoding="utf-8")

        with MemoryStore(self.db_path) as store:
            import_agy(store, sources=[("agy-cli", self.agy_dir)])
            row1 = store.get_session("conv-fallback-title", source="agy-cli")
            assert row1 is not None
            self.assertEqual(row1["title"], "Original AGY first turn title")

            turn2 = {
                "step_index": 1,
                "type": "USER_INPUT",
                "created_at": "2026-12-18T02:05:00Z",
                "content": "<USER_REQUEST>\nSecond turn should not overwrite title\n</USER_REQUEST>",
            }
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(turn2) + "\n")

            import_agy(store, sources=[("agy-cli", self.agy_dir)])
            row2 = store.get_session("conv-fallback-title", source="agy-cli")
            assert row2 is not None
            self.assertEqual(row2["title"], "Original AGY first turn title")


if __name__ == "__main__":
    unittest.main()
