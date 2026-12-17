"""Tests for incremental AGY transcript backfill importer."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from btr.importers.agy import import_agy
from btr.memory import MemoryReader, MemoryStore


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
        (logs1 / "transcript_full.jsonl").write_text(
            "\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8"
        )

        # Write wrapper conversation that must be skipped
        logs2 = self.agy_dir / "brain" / "conv-wrapper-1" / ".system_generated" / "logs"
        logs2.mkdir(parents=True)
        (logs2 / "transcript_full.jsonl").write_text(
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

            # Second run with unchanged files skips via checkpoint
            res2 = import_agy(store, sources=[("agy-cli", self.agy_dir)])
            self.assertEqual(res2.sessions_imported, 0)
            self.assertEqual(res2.sessions_skipped_unchanged, 1)
            self.assertEqual(res2.events_inserted, 0)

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


if __name__ == "__main__":
    unittest.main()
