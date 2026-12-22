"""Tests for unified SQLite + FTS5 memory store (v2) and read-only `mem` CLI."""
from __future__ import annotations

import base64
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from btr.memory import (
    MemoryQueryTimeoutError,
    MemoryReader,
    MemoryStore,
    normalize_utc_iso,
)
from btr.memory import main as mem_main
from btr.types import EventRecord, EventType


class TestMemory(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "memory.db"
        with MemoryStore(self.db_path) as store:
            store.upsert_session("s1", source="btr", cwd="/proj/a", title="Auth fix", model="gemini-4-neon")
            store.upsert_session("s2", source="agy-cli", cwd="/proj/b", title="DB migration", model="gemini-4-carbon")
            store.append_event(
                "s1",
                0,
                source="btr",
                event_type="user",
                role="user",
                content="Fix the rate-limiter bug in auth.py",
            )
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

            res2 = reader.search("rate-limiter")
            self.assertEqual(len(res2["hits"]), 1)
            self.assertEqual(res2["hits"][0]["session_id"], "s1")

            res3 = reader.search("prc_v2", source="btr")
            self.assertEqual(len(res3["hits"]), 0)

    def test_read_only_authorizer_blocks_attach_pragmas_and_writes(self) -> None:
        evil_db = Path(self.tmp.name) / "evil.db"
        with MemoryReader(self.db_path) as reader:
            for bad_sql in (
                f"ATTACH DATABASE '{evil_db}' AS evil",
                "PRAGMA table_info(sessions)",
                "PRAGMA data_version",
                "PRAGMA query_only = OFF",
                "DELETE FROM events",
                "DROP TABLE events",
                "INSERT INTO sessions(source, session_id) VALUES ('btr', 'x')",
                "UPDATE sessions SET title = 'hacked'",
            ):
                with self.assertRaises(sqlite3.Error, msg=f"should deny: {bad_sql}"):
                    reader.query(bad_sql)
            self.assertFalse(evil_db.exists(), "ATTACH must never create a file on disk")

            # Legitimate read-only FTS5 SELECT through `query()` still works!
            fts_res = reader.query("SELECT session_id FROM events_fts WHERE events_fts MATCH 'prc_v2'")
            self.assertEqual(fts_res["rows"], [["s2"]])

    def test_blob_serialization_and_negative_limit_rejection(self) -> None:
        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc = mem_main(["--db", str(self.db_path), "query", "SELECT X'deadbeef' AS b", "--format", "json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf_json.getvalue())
        expected_b64 = "base64:" + base64.b64encode(b"\xde\xad\xbe\xef").decode("ascii")
        self.assertEqual(parsed["rows"], [[expected_b64]])

        buf_tbl = io.StringIO()
        with redirect_stdout(buf_tbl):
            rc2 = mem_main(["--db", str(self.db_path), "query", "SELECT X'deadbeef' AS b", "--format", "table"])
        self.assertEqual(rc2, 0)
        self.assertIn("0xdeadbeef", buf_tbl.getvalue())

        # Negative limits rejected by argparse; search also rejects 0.
        for bad_argv in (
            ["--db", str(self.db_path), "query", "SELECT 1", "--limit", "-1"],
            ["--db", str(self.db_path), "search", "auth", "--limit", "-1"],
            ["--db", str(self.db_path), "search", "auth", "--limit", "0"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                mem_main(bad_argv)
            self.assertEqual(cm.exception.code, 2)

    def test_cross_source_composite_pk_fk_and_search_join(self) -> None:
        with MemoryStore(self.db_path) as store:
            store.upsert_session(
                "shared-conv",
                source="agy-cli",
                title="CLI Conversation",
                updated_at="2026-12-17T01:00:00Z",
            )
            store.upsert_session(
                "shared-conv",
                source="agy-app",
                title="App Conversation",
                updated_at="2026-12-17T01:00:00Z",
            )
            store.append_event(
                "shared-conv",
                0,
                source="agy-cli",
                event_type="user",
                content="cli_unique_marker_alpha",
                ts="2026-12-17T02:00:00Z",
            )
            store.append_event(
                "shared-conv",
                0,
                source="agy-app",
                event_type="user",
                content="app_unique_marker_beta",
                ts="2026-12-17T03:00:00Z",
            )

            # Composite FK rejects event for a (source, session_id) pair not in `sessions`.
            with self.assertRaises(sqlite3.IntegrityError):
                store.append_event("shared-conv", 0, source="btr", event_type="user", content="orphan")

            cli_sess = store.get_session("shared-conv", source="agy-cli")
            app_sess = store.get_session("shared-conv", source="agy-app")
            assert cli_sess is not None and app_sess is not None
            self.assertEqual(cli_sess["title"], "CLI Conversation")
            self.assertEqual(cli_sess["updated_at"], "2026-12-17T02:00:00.000Z")
            self.assertEqual(app_sess["title"], "App Conversation")
            self.assertEqual(app_sess["updated_at"], "2026-12-17T03:00:00.000Z")

        with MemoryReader(self.db_path) as reader:
            hit_cli = reader.search("cli_unique_marker_alpha")["hits"][0]
            hit_app = reader.search("app_unique_marker_beta")["hits"][0]
            self.assertEqual(hit_cli["title"], "CLI Conversation")
            self.assertEqual(hit_app["title"], "App Conversation")

    def test_canonical_utc_ms_timestamp_ordering(self) -> None:
        self.assertEqual(normalize_utc_iso("2026-12-17T04:20:07Z"), "2026-12-17T04:20:07.000Z")
        self.assertEqual(normalize_utc_iso("2026-12-17T04:20:07.997Z"), "2026-12-17T04:20:07.997Z")
        self.assertEqual(normalize_utc_iso("2026-12-16T22:20:07.500-06:00"), "2026-12-17T04:20:07.500Z")
        self.assertEqual(normalize_utc_iso("2026-12-17T04:20:07.123456789Z"), "2026-12-17T04:20:07.123Z")

        with MemoryStore(self.db_path) as store:
            store.upsert_session("ts-sess", source="btr", title="Timestamp Ordering")
            store.append_events_batch(
                [
                    EventRecord(
                        session_id="ts-sess",
                        seq=0,
                        ts="2026-12-17T04:20:07.997Z",
                        source="btr",
                        event_type=EventType.USER,
                        content="third",
                    ),
                    EventRecord(
                        session_id="ts-sess",
                        seq=1,
                        ts="2026-12-17T04:20:07Z",
                        source="btr",
                        event_type=EventType.USER,
                        content="first",
                    ),
                    EventRecord(
                        session_id="ts-sess",
                        seq=2,
                        ts="2026-12-16T22:20:07.500-06:00",
                        source="btr",
                        event_type=EventType.USER,
                        content="second",
                    ),
                ]
            )
        with MemoryReader(self.db_path) as reader:
            rows = reader.query("SELECT content, ts FROM events WHERE session_id = 'ts-sess' ORDER BY ts ASC")["rows"]
        self.assertEqual([r[0] for r in rows], ["first", "second", "third"])

    def test_exclusive_lock_never_wipes_memory_db_and_query_timeout_aborts_recursive_cte(self) -> None:
        # Hold an exclusive lock on memory.db in another connection.
        locker = sqlite3.connect(str(self.db_path), isolation_level=None)
        try:
            locker.execute("PRAGMA locking_mode=EXCLUSIVE")
            locker.execute("BEGIN EXCLUSIVE")
            locker.execute("INSERT INTO sessions(source, session_id, title) VALUES ('btr', 'lock-test', 'Held')")

            # Opening MemoryStore while exclusively locked must fail cleanly — NEVER unlink memory.db!
            orig_connect = sqlite3.connect

            def _fast_connect(*args, **kwargs):
                kwargs["timeout"] = 0.05
                return orig_connect(*args, **kwargs)

            from unittest import mock

            with (
                mock.patch("btr.memory.store.sqlite3.connect", side_effect=_fast_connect),
                self.assertRaises(sqlite3.OperationalError),
            ):
                MemoryStore(self.db_path)

            self.assertTrue(self.db_path.is_file(), "memory.db must NEVER be unlinked on lock contention")
            locker.execute("ROLLBACK")
        finally:
            locker.execute("PRAGMA locking_mode=NORMAL")
            locker.close()

        # All original sessions and events survived completely untouched!
        with MemoryReader(self.db_path) as reader:
            self.assertEqual(reader.stats(), (2, 4))

            # Infinite recursive CTE must abort cleanly via set_progress_handler().
            infinite_sql = (
                "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
                "SELECT MAX(x) FROM c"
            )
            with self.assertRaises(MemoryQueryTimeoutError):
                reader.query(infinite_sql, timeout_s=0.1)

        # CLI `mem query --timeout` exits cleanly with code 1 and descriptive timeout message.
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc = mem_main(
                [
                    "--db",
                    str(self.db_path),
                    "query",
                    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT MAX(x) FROM c",
                    "--timeout",
                    "0.1",
                ]
            )
        self.assertEqual(rc, 1)
        self.assertIn("timed out", err_buf.getvalue().lower())

    def test_append_live_event_batch_rowcount_and_module_entrypoint(self) -> None:
        with MemoryStore(self.db_path) as store:
            dup = store.append_event("s1", 0, source="btr", event_type="user", role="user", content="duplicate")
            self.assertIsNone(dup)
            self.assertEqual(store.next_seq("s1", "btr"), 3)

            seq_a, _ = store.append_live_event("s1", event_type="user", role="user", content="live prompt 1")
            seq_b, _ = store.append_live_event("s1", event_type="assistant", role="assistant", content="live reply 1")
            self.assertEqual((seq_a, seq_b), (3, 4))

            # Batch rowcount counts ONLY newly inserted rows, ignoring duplicates.
            inserted = store.append_events_batch(
                [
                    EventRecord(session_id="s1", seq=0, ts="", source="btr", event_type=EventType.USER, content="dup"),
                    EventRecord(session_id="s1", seq=5, ts="", source="btr", event_type=EventType.USER, content="new5"),
                    EventRecord(session_id="s1", seq=6, ts="", source="btr", event_type=EventType.USER, content="new6"),
                ]
            )
            self.assertEqual(inserted, 2)

        # Verify `python -m btr.memory` works directly (used by ~/.btr/bin/mem).
        proc = subprocess.run(
            [sys.executable, "-m", "btr.memory", "--db", str(self.db_path), "query", "SELECT COUNT(*) FROM events"],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["rows"], [[8]])


if __name__ == "__main__":
    unittest.main()
