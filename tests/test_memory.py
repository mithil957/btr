"""Tests for unified SQLite + FTS5 memory store and read-only `mem` CLI."""
from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from btr.memory import MemoryReader, MemoryStore
from btr.memory import main as mem_main


class TestMemory(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "memory.db"
        with MemoryStore(self.db_path) as store:
            store.upsert_session("s1", source="btr", cwd="/proj/a", title="Auth fix", model="gemini-4-neon")
            store.upsert_session("s2", source="agy-cli", cwd="/proj/b", title="DB migration", model="gemini-4-carbon")
            store.append_event("s1", 0, source="btr", event_type="user", role="user", content="Fix the rate-limiter bug in auth.py")
            store.append_event(
                "s1",
                1,
                source="btr",
                event_type="tool_call",
                role="assistant",
                content="Run tests: pytest tests/test_auth.py",
                payload={"command": "pytest tests/test_auth.py", "description": "Run tests"},
            )
            store.append_event(
                "s1",
                2,
                source="btr",
                event_type="tool_result",
                role="tool",
                content="FAILED tests/test_auth.py::test_burst - AssertionError: 429 expected",
                payload={"exit_code": 1, "command": "pytest tests/test_auth.py"},
            )
            store.append_event(
                "s2",
                0,
                source="agy-cli",
                event_type="assistant",
                role="assistant",
                content="Migrated electronics price column to prc_v2 in items_g2.",
                payload={"step_index": 0, "model": "gemini-4-carbon"},
            )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_describe_reports_schema_counts_and_payload_keys(self) -> None:
        with MemoryReader(self.db_path) as reader:
            info = reader.describe()
        self.assertEqual(info["sessions_count"], 2)
        self.assertEqual(info["events_count"], 4)
        table_names = {t["name"] for t in info["tables"]}
        self.assertTrue({"sessions", "events", "events_fts"}.issubset(table_names))
        by_key = {(g["source"], g["event_type"]): g for g in info["event_types"]}
        self.assertIn(("btr", "tool_call"), by_key)
        self.assertIn("command", by_key[("btr", "tool_call")]["payload_keys"])
        self.assertIn(("agy-cli", "assistant"), by_key)

    def test_fts5_search_cross_source_and_hyphen_fallback(self) -> None:
        with MemoryReader(self.db_path) as reader:
            res1 = reader.search("prc_v2")
            self.assertEqual(len(res1["hits"]), 1)
            self.assertEqual(res1["hits"][0]["session_id"], "s2")
            self.assertEqual(res1["hits"][0]["source"], "agy-cli")

            # Hyphenated query would fail raw FTS5 syntax without safe fallback
            res2 = reader.search("rate-limiter")
            self.assertEqual(len(res2["hits"]), 1)
            self.assertEqual(res2["hits"][0]["session_id"], "s1")

            # Source filtering
            res3 = reader.search("prc_v2", source="btr")
            self.assertEqual(len(res3["hits"]), 0)

    def test_read_only_enforcement(self) -> None:
        with MemoryReader(self.db_path) as reader:
            for bad_sql in (
                "DELETE FROM events",
                "DROP TABLE events",
                "INSERT INTO sessions(session_id, source) VALUES ('x', 'btr')",
                "UPDATE sessions SET title = 'hacked'",
            ):
                with self.assertRaises(sqlite3.Error):
                    reader.query(bad_sql)

    def test_idempotent_append_and_cli_json(self) -> None:
        with MemoryStore(self.db_path) as store:
            dup = store.append_event("s1", 0, source="btr", event_type="user", role="user", content="duplicate")
            self.assertIsNone(dup)
            self.assertEqual(store.next_seq("s1", "btr"), 3)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mem_main(["--db", str(self.db_path), "query", "SELECT COUNT(*) AS n FROM events", "--format", "json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["rows"], [[4]])


if __name__ == "__main__":
    unittest.main()
