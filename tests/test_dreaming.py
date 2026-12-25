"""Comprehensive unit, security, sandbox, and end-to-end tests for offline dreaming (`btr dream`)."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from btr.cli import main as btr_main
from btr.config import Config
from btr.dream import run_dream
from btr.dream_cli import main as dream_cli_main
from btr.dream_shell import (
    DREAM_ARTIFACTS_STAGE_DIRNAME,
    DREAM_OPS_FILENAME,
    DreamSandboxUnavailableError,
    DreamShellExecutor,
    build_bwrap_args,
    build_seatbelt_profile,
    resolve_sandbox_backend,
    sensitive_credential_paths,
)
from btr.engine import format_session_header
from btr.memory import DREAM_MEMORY_SOURCE, SCHEMA_VERSION, MemoryReader, MemoryStore
from btr.memory.cli import main as mem_main
from btr.providers.base import Provider, render_dream_prompt
from btr.session import SessionBusy, SessionLock, SessionStore
from btr.shell import PosixBashExecutor, build_shell_env
from btr.toolbox import ensure_builtin_shims
from btr.types import ToolCall, TranscriptItem, TurnResult, Usage

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_V2_SCHEMA_SQL = """
CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE sessions (
    source TEXT NOT NULL,
    session_id TEXT NOT NULL,
    cwd TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    parent_id TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    meta_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (source, session_id)
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    ts TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL,
    event_type TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(source, session_id, seq),
    FOREIGN KEY (source, session_id) REFERENCES sessions(source, session_id)
);
CREATE VIRTUAL TABLE events_fts USING fts5(
    content, event_type, source UNINDEXED, session_id UNINDEXED, seq UNINDEXED, ts UNINDEXED,
    content='events', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER events_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts(rowid, content, event_type, source, session_id, seq, ts)
    VALUES (new.id, new.content, new.event_type, new.source, new.session_id, new.seq, new.ts);
END;
"""


class _ScriptedProvider(Provider):
    """Deterministic multi-turn mock provider for end-to-end `btr dream` tests."""

    name = "scripted-dream"

    def __init__(self, turns: list[TurnResult]) -> None:
        self._turns = list(turns)
        self._idx = 0
        self.received_headers: list[str] = []

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        self.received_headers.append(session_header)
        if self._idx < len(self._turns):
            res = self._turns[self._idx]
            self._idx += 1
            return res
        return TurnResult(text="Done.", tool_calls=[], usage=Usage(10, 0, 5), model="mock-dream-v1")


def _seed_v2_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(_V2_SCHEMA_SQL)
        conn.execute("INSERT INTO schema_meta(key, value) VALUES ('schema_version', '2')")
        conn.execute(
            "INSERT INTO sessions(source, session_id, cwd, title, started_at, updated_at) "
            "VALUES ('btr', 'sess-v2-1', '/repo/demo', 'Legacy v2 session', '2026-01-01T00:00:00.000Z', '2026-01-01T00:05:00.000Z')"
        )
        conn.execute(
            "INSERT INTO events(session_id, seq, ts, source, event_type, role, content) "
            "VALUES ('sess-v2-1', 0, '2026-01-01T00:01:00.000Z', 'btr', 'user', 'user', 'legacy_v2_canary token here')"
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Schema v2 -> v3 upgrade & FTS5 rowid invariant
# ---------------------------------------------------------------------------


def test_schema_v2_to_v3_idempotent_upgrade_and_pre_v3_reader(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    _seed_v2_db(db_path)

    # Pre-v3 read-only reader must not crash even when `dreams` table doesn't exist yet.
    with MemoryReader(db_path) as reader:
        desc = reader.describe()
        assert desc["sessions_count"] == 1
        assert desc["events_count"] == 1
        assert desc["dreams_count"] == 0
        assert reader.active_dream_counts(workdir="/repo/demo") == (0, 0)
        assert reader.dream_list()["dreams"] == []
        res_all = reader.search("legacy_v2_canary")
        assert len(res_all["hits"]) == 1
        assert res_all["hits"][0]["layer"] == "raw"
        assert reader.search("legacy_v2_canary", layer="dream")["hits"] == []

    # Opening MemoryStore upgrades v2 -> v3 idempotently without touching existing sessions/events.
    with MemoryStore(db_path) as store:
        ver = store.conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()[0]
        assert ver == SCHEMA_VERSION == "3"
        assert store.stats() == (1, 1)

    # Re-opening is idempotent.
    with MemoryStore(db_path) as store:
        assert store.stats() == (1, 1)
        row = store.upsert_dream(
            "v3-note",
            kind="lesson",
            scope="/repo/demo",
            title="Upgrade safe",
            content="WAL migration preserved legacy events",
            dream_id="dream-1",
        )
        assert row["id"] == "v3-note"
        assert store.stats() == (1, 1)


def test_dreams_fts5_on_conflict_preserves_rowid_and_consistency(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    with MemoryStore(db_path) as store:
        store.upsert_dream(
            "wal-lesson",
            kind="lesson",
            scope="/repo/btr",
            title="Initial title alpha_old",
            content="Body containing obsolete_phrase_111",
            dream_id="d1",
            payload={"tags": ["sqlite"]},
        )
        rowid_1 = store.conn.execute("SELECT rowid, created_at FROM dreams WHERE id = 'wal-lesson'").fetchone()
        assert rowid_1 is not None
        first_rowid = int(rowid_1["rowid"])
        first_created = str(rowid_1["created_at"])

        # Multiple updates via upsert_dream must keep the exact same rowid and created_at.
        store.upsert_dream(
            "wal-lesson",
            title="Updated title beta_new",
            content="Body containing refreshed_phrase_222",
            dream_id="d2",
            payload={"confidence": "high"},
            merge_payload=True,
            links=[{"rel": "relates_to", "to": "other-note"}],
        )
        store.upsert_dream(
            "wal-lesson",
            content="Final body gamma_final_333",
            dream_id="d3",
        )
        rowid_3 = store.conn.execute("SELECT rowid, created_at, payload_json FROM dreams WHERE id = 'wal-lesson'").fetchone()
        assert int(rowid_3["rowid"]) == first_rowid
        assert str(rowid_3["created_at"]) == first_created
        payload = json.loads(str(rowid_3["payload_json"]))
        assert payload["tags"] == ["sqlite"]
        assert payload["confidence"] == "high"
        assert payload["links"] == [{"rel": "relates_to", "to": "other-note"}]

        # SQLite FTS5 internal integrity check must pass with zero corruption!
        store.conn.execute("INSERT INTO dreams_fts(dreams_fts) VALUES('integrity-check')")

    with MemoryReader(db_path) as reader:
        assert reader.search("obsolete_phrase_111", layer="dream")["hits"] == []
        assert reader.search("refreshed_phrase_222", layer="dream")["hits"] == []
        hits = reader.search("gamma_final_333", layer="dream")["hits"]
        assert len(hits) == 1
        assert hits[0]["id"] == "wal-lesson"
        assert hits[0]["title"] == "Updated title beta_new"


# ---------------------------------------------------------------------------
# 2. mem describe, balanced mem search, mem dream, and mem query graph/joins
# ---------------------------------------------------------------------------


def test_mem_describe_balanced_search_and_dream_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "memory.db"
    with MemoryStore(db_path) as store:
        store.upsert_session("s1", source="btr", cwd="/repo/alpha", title="Alpha session")
        for i in range(10):
            store.append_event(
                "s1",
                i,
                source="btr",
                event_type="assistant",
                role="assistant",
                content=f"Raw event #{i} discussing shared_wal_token in detail",
                ts=f"2026-12-20T00:00:{i:02d}.000Z",
            )
        for i in range(10):
            store.upsert_dream(
                f"dream-note-{i}",
                kind="lesson" if i % 2 == 0 else "fact",
                scope="/repo/alpha" if i < 5 else "",
                title=f"Dream note #{i}",
                content=f"Consolidated synthesis #{i} for shared_wal_token",
                dream_id="dream-run-1",
                payload={"tags": ["wal"], "confidence": 0.9},
                links=[{"rel": "relates_to", "to": "dream-note-0"}] if i == 1 else None,
                evidence=[{"source": "btr", "session_id": "s1", "seq": [0, 2]}] if i == 0 else None,
            )
        # Add a kind='run' row — must be excluded from default search & active list.
        store.upsert_dream(
            "run:dream-run-1",
            kind="run",
            title="Dream run log",
            content="Processed shared_wal_token across sessions",
            dream_id="dream-run-1",
            payload={"status": "completed", "watermark_after": "2026-12-20T00:00:09.000Z"},
        )

    with MemoryReader(db_path) as reader:
        # 1. describe() includes dreams breakdown and excludes dreams_fts_* shadow tables.
        desc = reader.describe()
        table_names = [t["name"] for t in desc["tables"]]
        assert "dreams" in table_names
        assert "dreams_fts" in table_names
        assert not any(name.startswith("dreams_fts_") for name in table_names)
        assert desc["dreams_count"] == 11
        assert desc["dreams_active_count"] == 10
        kinds_seen = {(g["status"], g["kind"]): g for g in desc["dream_types"]}
        assert kinds_seen[("active", "lesson")]["dream_count"] == 5
        assert "tags" in kinds_seen[("active", "lesson")]["payload_keys"]

        # 2. Balanced RRF search (--in all) prevents one layer from starving the other!
        res_all = reader.search("shared_wal_token", limit=6)
        assert res_all["layer"] == "all"
        assert len(res_all["hits"]) == 6
        layers = [h["layer"] for h in res_all["hits"]]
        assert layers.count("dream") == 3
        assert layers.count("raw") == 3
        # kind='run' is excluded by default.
        assert all(h.get("kind") != "run" for h in res_all["hits"] if h["layer"] == "dream")

        # 3. --source / --session auto-narrow default --in all -> raw!
        res_src = reader.search("shared_wal_token", source="btr", limit=6)
        assert res_src["layer"] == "raw"
        assert all(h["layer"] == "raw" for h in res_src["hits"])

        res_sess = reader.search("shared_wal_token", session_id="s1", limit=4)
        assert res_sess["layer"] == "raw"
        assert all(h["layer"] == "raw" for h in res_sess["hits"])

        # 4. --type filters kind on dreams and event_type on raw!
        res_lesson = reader.search("shared_wal_token", layer="dream", event_type="lesson", limit=10)
        assert len(res_lesson["hits"]) == 5
        assert all(h["kind"] == "lesson" for h in res_lesson["hits"])

        # 5. dream_get shows outbound + inbound backlinks and evidence!
        d0 = reader.dream_get("dream-note-0")
        assert d0["id"] == "dream-note-0"
        assert len(d0["evidence"]) == 1
        assert len(d0["inbound_links"]) == 1
        assert d0["inbound_links"][0]["from"] == "dream-note-1"
        assert d0["inbound_links"][0]["rel"] == "relates_to"

    # CLI formatting checks: [dream:<kind>] and [raw:<source>] tags + `mem dream <id>`.
    rc = mem_main(["--db", str(db_path), "search", "shared_wal_token", "--limit", "4"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[dream:" in out
    assert "[raw:btr]" in out

    rc = mem_main(["--db", str(db_path), "dream", "dream-note-0"])
    assert rc == 0
    detail_out = capsys.readouterr().out
    assert "Dream: dream-note-0 [lesson]" in detail_out
    assert "Inbound links:" in detail_out
    assert "dream-note-1" in detail_out
    assert "Evidence:" in detail_out


def test_mem_query_recursive_graph_walk_and_provenance_join_readonly(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    with MemoryStore(db_path) as store:
        store.upsert_session("s-prov", source="btr", cwd="/repo/x", title="Provenance session")
        store.append_event("s-prov", 0, source="btr", event_type="user", role="user", content="Root cause evidence")
        store.upsert_dream("n1", kind="note", title="Node 1", links=[{"rel": "leads_to", "to": "n2"}])
        store.upsert_dream("n2", kind="note", title="Node 2", links=[{"rel": "solved_by", "to": "n3"}])
        store.upsert_dream(
            "n3",
            kind="procedure",
            title="Node 3 fix",
            evidence=[{"source": "btr", "session_id": "s-prov", "seq": [0]}],
        )

    with MemoryReader(db_path) as reader:
        # 1. Multi-hop WITH RECURSIVE graph traversal via json_each
        walk_sql = """
        WITH RECURSIVE walk(id, depth) AS (
            SELECT 'n1', 0
            UNION
            SELECT json_extract(j.value, '$.to'), w.depth + 1
            FROM walk w
            JOIN dreams d ON d.id = w.id
            JOIN json_each(d.payload_json, '$.links') j
            WHERE w.depth < 4
        )
        SELECT w.depth, d.id, d.title FROM walk w JOIN dreams d ON d.id = w.id ORDER BY w.depth
        """
        walk = reader.query(walk_sql)
        assert walk["rows"] == [[0, "n1", "Node 1"], [1, "n2", "Node 2"], [2, "n3", "Node 3 fix"]]

        # 2. Cross-layer provenance join back to sessions + events
        prov_sql = """
        SELECT d.id, s.session_id, e.content
        FROM dreams d, json_each(d.payload_json, '$.evidence') ev
        JOIN sessions s
          ON s.source = json_extract(ev.value, '$.source')
         AND s.session_id = json_extract(ev.value, '$.session_id')
        JOIN events e
          ON e.source = s.source
         AND e.session_id = s.session_id
         AND e.seq = json_extract(ev.value, '$.seq[0]')
        WHERE d.id = 'n3'
        """
        prov = reader.query(prov_sql)
        assert prov["rows"] == [["n3", "s-prov", "Root cause evidence"]]

        # 3. Strictly read-only: writes to dreams are denied by SQLite authorizer!
        for bad_sql in (
            "INSERT INTO dreams(id, created_at, updated_at) VALUES ('x', '2026-01-01', '2026-01-01')",
            "DELETE FROM dreams WHERE id = 'n1'",
            "UPDATE dreams SET status = 'archived' WHERE id = 'n1'",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                reader.query(bad_sql)


# ---------------------------------------------------------------------------
# 3. Dream write CLI (`dream_cli.py`) gating, JSON array & JSONL apply, artifacts
# ---------------------------------------------------------------------------


def test_dream_cli_gated_outside_dream_session(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("BTR_DREAM_RUN_ID", raising=False)
    monkeypatch.delenv("BTR_DREAM_STAGE_DIR", raising=False)
    rc = dream_cli_main(["put", "note-1", "--title", "Should fail"])
    assert rc == 2
    assert "only available inside an active `btr dream` session" in capsys.readouterr().err


def test_dream_cli_apply_json_array_jsonl_and_atomic_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stage_dir = tmp_path / "scratch"
    stage_dir.mkdir()
    monkeypatch.setenv("BTR_DREAM_RUN_ID", "dream-test-1")
    monkeypatch.setenv("BTR_DREAM_STAGE_DIR", str(stage_dir))

    # 1. Invalid batch in `dream apply` must write ZERO ops and copy ZERO artifacts!
    good_file = stage_dir / "helper.py"
    good_file.write_text("print('hi')\n", encoding="utf-8")
    bad_batch = json.dumps(
        [
            {"op": "artifact", "id": "art-1", "title": "Helper", "file": str(good_file)},
            {"op": "put", "id": "bad-status", "status": "bogus_status"},
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(bad_batch))
    assert dream_cli_main(["apply"]) == 1
    assert not (stage_dir / DREAM_OPS_FILENAME).exists()
    art_stage = stage_dir / DREAM_ARTIFACTS_STAGE_DIRNAME
    assert not art_stage.exists() or list(art_stage.iterdir()) == []
    capsys.readouterr()

    # 2. Valid JSON array batch stages cleanly.
    good_array = json.dumps(
        [
            {
                "op": "put",
                "id": "fact-a",
                "kind": "fact",
                "title": "Fact A",
                "content": "Array batch works",
                "tags": ["batch"],
                "links": ["relates_to:art-1"],
                "evidence": ["btr:s1:0-3"],
            },
            {
                "op": "artifact",
                "id": "art-1",
                "title": "Helper script",
                "file": str(good_file),
                "content": "Reusable helper",
            },
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(good_array))
    assert dream_cli_main(["apply"]) == 0
    assert "staged apply: 2 op(s)" in capsys.readouterr().out

    # 3. Valid JSONL stream also stages cleanly.
    jsonl_stream = "\n".join(
        [
            json.dumps({"op": "put", "id": "fact-b", "kind": "lesson", "title": "Fact B", "content": "JSONL works"}),
            json.dumps({"op": "archive", "id": "fact-a", "status": "superseded", "reason": "replaced by fact-b"}),
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(jsonl_stream))
    assert dream_cli_main(["apply"]) == 0
    assert "staged apply: 2 op(s)" in capsys.readouterr().out

    # 4. Symlink artifact source is rejected by `dream artifact`.
    sym = stage_dir / "link.txt"
    sym.symlink_to(good_file)
    assert dream_cli_main(["artifact", str(sym), "--id", "bad-sym", "--title", "Symlink"]) == 1
    assert "symlink" in capsys.readouterr().err.lower()

    ops_lines = (stage_dir / DREAM_OPS_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(ops_lines) == 4


# ---------------------------------------------------------------------------
# 4. Host flush bridge security (O_NOFOLLOW, size cap, path escape, immutability)
# ---------------------------------------------------------------------------


def test_host_flush_artifacts_security_and_footer(tmp_path: Path) -> None:
    home = tmp_path / "btr_home"
    home.mkdir()
    scratch = home / "dreams" / "work" / "dream-sec-1"
    session_dir = home / "sessions" / "dream-sec-1"
    session_dir.mkdir(parents=True)
    db_path = home / "memory.db"

    with MemoryStore(db_path) as store:
        store.upsert_session("raw-1", source="btr", title="Raw session")
        store.append_event("raw-1", 0, source="btr", event_type="user", role="user", content="Immutable raw event")

        shell = DreamShellExecutor(
            home=home,
            dream_id="dream-sec-1",
            scratch_dir=scratch,
            session_dir=session_dir,
            store=store,
            sandbox="unsafe-none",
            max_artifact_bytes=128,
        )

        # Stage ops manually: 2 distinct artifacts with the same basename (must not clobber),
        # 1 symlink attack, 1 FIFO DoS trap, 1 path escape, 1 oversize file.
        good_bytes = b"hello safe artifact\n"
        good_bytes_2 = b"second distinct artifact\n"
        (shell.artifacts_stage_dir / "good.txt").write_bytes(good_bytes)
        (shell.artifacts_stage_dir / "good2.txt").write_bytes(good_bytes_2)
        secret_outside = tmp_path / "host_secret.txt"
        secret_outside.write_text("TOP_SECRET", encoding="utf-8")
        (shell.artifacts_stage_dir / "evil_sym.txt").symlink_to(secret_outside)
        (shell.artifacts_stage_dir / "huge.bin").write_bytes(b"X" * 512)
        fifo_path = shell.artifacts_stage_dir / "trap.fifo"
        if hasattr(os, "mkfifo"):
            os.mkfifo(fifo_path)

        staged: list[dict[str, Any]] = [
            {"op": "artifact", "id": "art-good", "title": "Good", "staged_file": "good.txt", "artifact_name": "report.txt"},
            {"op": "artifact", "id": "art-good-2", "title": "Good 2", "staged_file": "good2.txt", "artifact_name": "report.txt"},
            {"op": "artifact", "id": "art-sym", "title": "Evil sym", "staged_file": "evil_sym.txt"},
            {"op": "artifact", "id": "art-esc", "title": "Escape", "staged_file": "../host_secret.txt"},
            {"op": "artifact", "id": "art-huge", "title": "Huge", "staged_file": "huge.bin"},
            {"op": "archive", "id": "missing-id", "status": "archived"},
        ]
        expected_errors = 4
        if hasattr(os, "mkfifo"):
            staged.append({"op": "artifact", "id": "art-fifo", "title": "FIFO trap", "staged_file": "trap.fifo"})
            expected_errors += 1
        shell.ops_file.write_text("\n".join(json.dumps(x) for x in staged) + "\n", encoding="utf-8")

        summary = shell.flush_staged_ops()
        assert summary.staged_found is True
        assert summary.committed == 2
        assert summary.artifacts_copied == 2
        assert summary.ids == ("art-good", "art-good-2")
        assert len(summary.errors) == expected_errors
        assert not shell.ops_file.exists()

        footer = summary.format_footer()
        assert "[dream] committed 2 op(s)" in footer
        assert "2 artifact(s)" in footer
        assert f"{expected_errors} error(s):" in footer

        # Verify copied artifact bytes & sha256 on host (neither clobbered the other)!
        dest = home / "dreams" / "artifacts" / "dream-sec-1" / "report.txt"
        assert dest.is_file()
        assert dest.read_bytes() == good_bytes

        # Raw sessions & events remained 100% untouched!
        assert store.stats() == (1, 1)

    with MemoryReader(db_path) as reader:
        art = reader.dream_get("art-good")
        assert art["artifact"] is not None
        assert art["artifact"]["sha256"] == hashlib.sha256(good_bytes).hexdigest()
        assert art["artifact"]["size_bytes"] == len(good_bytes)
        assert art["artifact"]["path"] == str(dest.resolve())

        art2 = reader.dream_get("art-good-2")
        assert art2["artifact"] is not None
        assert art2["artifact"]["sha256"] == hashlib.sha256(good_bytes_2).hexdigest()
        assert art2["artifact"]["path"] != art["artifact"]["path"]
        assert Path(art2["artifact"]["path"]).read_bytes() == good_bytes_2


# ---------------------------------------------------------------------------
# 5. Sandbox backend selection, Linux bwrap builder, macOS Seatbelt live tests
# ---------------------------------------------------------------------------


def test_sandbox_resolution_fail_closed_and_bwrap_builder(tmp_path: Path) -> None:
    # Fail-closed resolution across platforms.
    assert resolve_sandbox_backend("auto", platform="darwin", which_fn=lambda _: "/usr/bin/sandbox-exec") == "seatbelt"
    assert resolve_sandbox_backend("auto", platform="linux", which_fn=lambda name: "/usr/bin/bwrap" if name == "bwrap" else None) == "bwrap"
    with pytest.raises(DreamSandboxUnavailableError):
        resolve_sandbox_backend("auto", platform="linux", which_fn=lambda _: None)
    with pytest.raises(DreamSandboxUnavailableError):
        resolve_sandbox_backend("auto", platform="win32", which_fn=lambda _: None)
    with pytest.raises(DreamSandboxUnavailableError):
        resolve_sandbox_backend("docker", platform="linux", which_fn=lambda _: None)
    assert resolve_sandbox_backend("auto", platform="win32", unsafe_no_sandbox=True) == "unsafe-none"

    # Linux bwrap builder masks ONLY existing credential paths (no launch failure on missing paths).
    fake_user = tmp_path / "user"
    fake_home = fake_user / ".btr"
    (fake_home).mkdir(parents=True)
    (fake_home / "auth.json").write_text('{"secret": "1"}', encoding="utf-8")
    (fake_user / ".ssh").mkdir()
    # Notice: .aws, .gnupg, .netrc, .pi do NOT exist.

    cred_paths = sensitive_credential_paths(btr_home_dir=fake_home, user_home=fake_user)
    scratch = tmp_path / "scratch"
    session = tmp_path / "session"
    scratch.mkdir()
    session.mkdir()

    args_no_net = build_bwrap_args(
        scratch_dir=scratch,
        session_dir=session,
        command="echo hi",
        deny_read_paths=cred_paths,
        allow_network=False,
    )
    assert "--ro-bind" in args_no_net
    assert "--unshare-net" in args_no_net
    joined = " ".join(args_no_net)
    assert f"--ro-bind /dev/null {(fake_home / 'auth.json').resolve()}" in joined
    assert f"--tmpfs {(fake_user / '.ssh').resolve()}" in joined
    assert ".aws" not in joined
    assert ".netrc" not in joined

    args_with_net = build_bwrap_args(
        scratch_dir=scratch,
        session_dir=session,
        command="echo hi",
        deny_read_paths=cred_paths,
        allow_network=True,
    )
    assert "--unshare-net" not in args_with_net

    # Seatbelt profile denies even nonexistent credential paths & outbound network by default.
    profile = build_seatbelt_profile(
        scratch_dir=scratch,
        session_dir=session,
        deny_read_paths=cred_paths,
        allow_network=False,
    )
    assert "(deny file-write*)" in profile
    assert "(deny network-outbound)" in profile
    assert str((fake_home / "auth.json").resolve()) in profile
    assert str((fake_user / ".aws").resolve()) in profile
    assert str((fake_user / ".netrc").resolve()) in profile


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt sandbox-exec live verification")
def test_macos_seatbelt_readonly_credentials_network_and_live_wal_visibility(tmp_path: Path) -> None:
    """Empirically verify macOS Seatbelt read-only enforcement, secret scrubbing, credential deny,
    network block, AND live cross-turn SQLite WAL `-shm`/`-wal` update visibility before & after checkpoint!"""
    fake_user = tmp_path / "fake_user"
    home = fake_user / ".btr"
    home.mkdir(parents=True)
    ensure_builtin_shims(home)

    # Plant fake credentials to verify Seatbelt read-deny.
    auth_file = home / "auth.json"
    auth_file.write_text('{"deepseek": {"api_key": "SUPER_SECRET_KEY_123"}}\n', encoding="utf-8")
    ssh_dir = fake_user / ".ssh"
    ssh_dir.mkdir()
    ssh_key = ssh_dir / "id_ed25519"
    ssh_key.write_text("PRIVATE_SSH_KEY_MATERIAL\n", encoding="utf-8")

    # Plant a readable host repo file outside scratch (must be readable & copyable, NOT writable!).
    host_repo = tmp_path / "host_repo"
    host_repo.mkdir()
    repo_file = host_repo / "app.py"
    repo_file.write_text("VALUE = 42\n", encoding="utf-8")

    dream_id = "dream-seatbelt-live"
    scratch = home / "dreams" / "work" / dream_id
    session_dir = home / "sessions" / dream_id
    (session_dir / "log" / "outputs").mkdir(parents=True)
    db_path = home / "memory.db"

    async def _run_checks() -> None:
        with MemoryStore(db_path) as store:
            # Host writes initial rows BEFORE Turn 1 (materializing memory.db-wal / memory.db-shm).
            store.upsert_session("awake-1", source="btr", cwd=str(host_repo), title="Awake session")
            store.append_event(
                "awake-1",
                0,
                source="btr",
                event_type="assistant",
                role="assistant",
                content="Found alpha_wal_visibility_token in host repo",
                ts="2026-12-22T10:00:00.000Z",
            )
            store.upsert_session(dream_id, source=DREAM_MEMORY_SOURCE, cwd=str(scratch), title="dream")

            shell = DreamShellExecutor(
                home=home,
                dream_id=dream_id,
                scratch_dir=scratch,
                session_dir=session_dir,
                store=store,
                sandbox="seatbelt",
                allow_network=False,
                user_home=fake_user,
            )
            shell.validate()
            base_env = build_shell_env(
                home=home,
                memory_db=db_path,
                session_dir=session_dir,
                session_id=dream_id,
                scrub_secrets=True,
            )
            # Inject a dummy secret env var to verify DreamShellExecutor scrubs it too.
            base_env["DEEPSEEK_API_KEY"] = "LEAKED_ENV_KEY_999"

            # 1. Scratch + transcript.json RW works; host repo & session config.toml are read-only!
            r1 = await shell.run(
                f'cp "{repo_file}" ./app_copy.py && echo "{{}}" > "{session_dir}/transcript.json" && cat ./app_copy.py',
                cwd=scratch,
                timeout_s=15,
                out_file=session_dir / "log" / "outputs" / "c1.txt",
                env=base_env,
            )
            assert r1.exit_code == 0, r1.shown_output
            assert "VALUE = 42" in r1.shown_output

            r_cfg = await shell.run(
                f'echo "pwn" > "{session_dir}/config.toml"',
                cwd=scratch,
                timeout_s=15,
                out_file=session_dir / "log" / "outputs" / "c1b.txt",
                env=base_env,
            )
            assert r_cfg.exit_code != 0
            assert not (session_dir / "config.toml").exists()

            r_ro = await shell.run(
                f'echo "hacked" > "{host_repo}/pwn.txt"',
                cwd=scratch,
                timeout_s=15,
                out_file=session_dir / "log" / "outputs" / "c2.txt",
                env=base_env,
            )
            assert r_ro.exit_code != 0
            assert not (host_repo / "pwn.txt").exists()

            # 2. Sensitive credential paths are read-denied AND secret env vars are scrubbed!
            r_cred = await shell.run(
                f'cat "{auth_file}" 2>&1; echo "---"; cat "{ssh_key}" 2>&1; echo "---"; echo "ENV=$DEEPSEEK_API_KEY"',
                cwd=scratch,
                timeout_s=15,
                out_file=session_dir / "log" / "outputs" / "c3.txt",
                env=base_env,
            )
            assert "SUPER_SECRET_KEY_123" not in r_cred.full_text
            assert "PRIVATE_SSH_KEY_MATERIAL" not in r_cred.full_text
            assert "LEAKED_ENV_KEY_999" not in r_cred.full_text
            assert "ENV=" in r_cred.full_text

            # 3. Direct SQLite writes to memory.db inside sandbox FAIL with readonly database!
            r_sqlw = await shell.run(
                '"$BTR_PYTHON" -c "import os, sqlite3; c=sqlite3.connect(os.environ[\'BTR_MEMORY_DB\']); '
                'c.execute(\'DELETE FROM events\')"',
                cwd=scratch,
                timeout_s=15,
                out_file=session_dir / "log" / "outputs" / "c4.txt",
                env=base_env,
            )
            assert r_sqlw.exit_code != 0
            assert "readonly" in r_sqlw.full_text.lower() or "unable to open" in r_sqlw.full_text.lower()

            # 4. Outbound network is blocked inside sandbox!
            r_net = await shell.run(
                '"$BTR_PYTHON" -c "import socket; s=socket.socket(); s.settimeout(2); s.connect((\'1.1.1.1\', 80))"',
                cwd=scratch,
                timeout_s=15,
                out_file=session_dir / "log" / "outputs" / "c5.txt",
                env=base_env,
            )
            assert r_net.exit_code != 0

            # 5. Live cross-turn WAL -shm/-wal visibility:
            # Turn A: sandbox reads initial row via `mem search`, and stages a dream via `dream put`.
            r_t1 = await shell.run(
                'mem search "alpha_wal_visibility_token" --in raw && '
                'dream put wal-live-note --kind lesson --title "WAL Live" '
                '--content "Found beta_wal_flushed_token after host commit" '
                '--cite btr:awake-1:0',
                cwd=scratch,
                timeout_s=15,
                out_file=session_dir / "log" / "outputs" / "c6.txt",
                env=base_env,
            )
            assert r_t1.exit_code == 0, r_t1.shown_output
            assert "alpha_wal_visibility_token" in r_t1.shown_output
            assert "[dream] committed 1 op(s) (1 upserted)" in r_t1.shown_output

            # Turn B: NEXT sandbox command immediately sees host-committed WAL row via `mem search`!
            r_t2 = await shell.run(
                'mem search "beta_wal_flushed_token" --in dream && mem dream wal-live-note',
                cwd=scratch,
                timeout_s=15,
                out_file=session_dir / "log" / "outputs" / "c7.txt",
                env=base_env,
            )
            assert r_t2.exit_code == 0, r_t2.shown_output
            assert "[dream:lesson] wal-live-note" in r_t2.shown_output
            assert "awake-1" in r_t2.shown_output

            # Host runs PRAGMA wal_checkpoint(TRUNCATE); Turn C inside sandbox MUST STILL READ cleanly!
            store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            r_t3 = await shell.run(
                'mem search "beta_wal_flushed_token" --in dream && mem search "alpha_wal_visibility_token" --in raw',
                cwd=scratch,
                timeout_s=15,
                out_file=session_dir / "log" / "outputs" / "c8.txt",
                env=base_env,
            )
            assert r_t3.exit_code == 0, r_t3.shown_output
            assert "wal-live-note" in r_t3.shown_output
            assert "alpha_wal_visibility_token" in r_t3.shown_output

    asyncio.run(_run_checks())


# ---------------------------------------------------------------------------
# 6. End-to-end `btr dream` runner, lock, anti-recursion, scratch retention,
#    `status`, `reset`, and `[SESSION CONTEXT]` 1-line active dream hint
# ---------------------------------------------------------------------------


def test_end_to_end_btr_dream_lock_antirecursion_scratch_status_reset_and_header(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "btr_home"
    home.mkdir()
    repo_dir = tmp_path / "my_project"
    repo_dir.mkdir()
    db_path = home / "memory.db"

    with MemoryStore(db_path) as store:
        store.upsert_session("awake-s1", source="btr", cwd=str(repo_dir), title="Fix WAL bug")
        store.append_event(
            "awake-s1",
            0,
            source="btr",
            event_type="user",
            role="user",
            content="Debug why SQLite WAL fails read-only when cleanly closed",
            ts="2026-12-22T12:00:00.000Z",
        )
        store.append_event(
            "awake-s1",
            1,
            source="btr",
            event_type="assistant",
            role="assistant",
            content="Keeping the host MemoryStore connection open materializes -shm for read-only readers.",
            ts="2026-12-22T12:01:00.000Z",
        )

    # Verify dream_prompt.md renders cleanly for all provider modes.
    for mode in ("native_tool", "agy_finish_tool", "raw_json"):
        rendered = render_dream_prompt(shell_name="dream-seatbelt bash -c", response_mode=mode)
        assert "offline consolidation" in rendered
        assert "btr-dream" in rendered
        assert "dream apply" in rendered

    # Verify awake [SESSION CONTEXT] header is unchanged when 0 active dreams exist.
    sess_store = SessionStore(home)
    with sess_store.create(Config(workdir=str(repo_dir)), session_id="awake-check-0") as s0:
        hdr0 = format_session_header(s0, PosixBashExecutor())
        assert "dreams:" not in hdr0

    # Verify `~/.btr/dream.lock` rejects overlapping runs!
    with SessionLock(home / "dream.lock", "dream"):
        with pytest.raises(SessionBusy):
            asyncio.run(
                run_dream(
                    home=home,
                    sandbox="auto" if sys.platform == "darwin" else "unsafe-none",
                    provider_override=_ScriptedProvider([]),
                    quiet=True,
                )
            )
        assert btr_main(["--home", str(home), "dream", "--unsafe-no-sandbox", "--quiet"]) == 2
        capsys.readouterr()

    # Run a full 2-turn dream session (using real macOS Seatbelt on Darwin!).
    sandbox_mode = "seatbelt" if sys.platform == "darwin" else "unsafe-none"
    scripted = _ScriptedProvider(
        [
            TurnResult(
                text="Consolidating WAL insight and saving a diagnostic snippet.",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="shell",
                        command=(
                            'echo "check_wal() { echo ok; }" > wal_check.sh && '
                            f'dream put wal-shm-invariant --kind lesson --scope "{repo_dir}" '
                            '--title "SQLite WAL requires open -shm for ro sandbox" '
                            '--content "Keep host MemoryStore open so memory.db-shm stays materialized." '
                            '--tag sqlite --cite btr:awake-s1:0-1 && '
                            'dream artifact wal_check.sh --id art-wal-check --title "WAL check script" '
                            f'--scope "{repo_dir}" --link relates_to:wal-shm-invariant'
                        ),
                        description="Create scratch script and stage dream lesson + artifact",
                    )
                ],
                usage=Usage(120, 40, 60),
                model="scripted-v1",
            ),
            TurnResult(
                text="Consolidated 1 lesson (`wal-shm-invariant`) and 1 artifact (`art-wal-check`).",
                tool_calls=[],
                usage=Usage(180, 100, 35),
                model="scripted-v1",
            ),
        ]
    )

    result = asyncio.run(
        run_dream(
            home=home,
            scope=str(repo_dir),
            sandbox=sandbox_mode,
            provider_override=scripted,
            quiet=True,
        )
    )
    assert result.status == "completed"
    assert result.ops_committed == 2
    assert result.flush_errors == 0
    assert result.turns == 2
    assert result.watermark_before == ""
    assert result.watermark_after == "2026-12-22T12:01:00.000Z"

    # Scratch directory MUST be retained intact after dream completion!
    scratch_path = Path(result.scratch_dir)
    assert scratch_path.is_dir()
    assert (scratch_path / "wal_check.sh").is_file()

    # Dream session MUST be archived under source='btr-dream' (anti-recursion) and excluded from
    # default raw search unless explicitly requested via --source btr-dream or --session!
    with MemoryReader(db_path) as reader:
        dream_sess = reader.session_events(result.dream_id, source=DREAM_MEMORY_SOURCE)
        assert dream_sess["session"]["source"] == DREAM_MEMORY_SOURCE
        assert dream_sess["event_count"] >= 3

        default_raw = reader.search("wal-shm-invariant", layer="raw")["hits"]
        assert all(h["source"] != DREAM_MEMORY_SOURCE for h in default_raw)
        explicit_dream_raw = reader.search("wal-shm-invariant", source=DREAM_MEMORY_SOURCE)["hits"]
        assert len(explicit_dream_raw) >= 1

        # Run row exists with watermark metadata.
        run_row = reader.dream_get(f"run:{result.dream_id}")
        assert run_row["kind"] == "run"
        assert run_row["payload"]["status"] == "completed"
        assert run_row["payload"]["ops_committed"] == 2
        assert run_row["payload"]["scratch_dir"] == str(scratch_path)

        # Artifact row points to copied & hashed host artifact.
        art_row = reader.dream_get("art-wal-check")
        assert art_row["artifact"] is not None
        assert Path(art_row["artifact"]["path"]).is_file()

    # Awake [SESSION CONTEXT] header now appends the compact 1-line active dream count hint!
    with sess_store.create(Config(workdir=str(repo_dir)), session_id="awake-check-1") as s1:
        hdr1 = format_session_header(s1, PosixBashExecutor())
        assert "dreams: 2 active (2 scoped to workdir)" in hdr1

    other_dir = tmp_path / "unrelated_repo"
    other_dir.mkdir()
    with sess_store.create(Config(workdir=str(other_dir)), session_id="awake-check-2") as s2:
        hdr2 = format_session_header(s2, PosixBashExecutor())
        assert "dreams: 2 active\n" not in hdr2 and hdr2.endswith("dreams: 2 active")

    # `btr dream status --json` excludes `btr-dream` events so pending raw events == 0!
    assert btr_main(["--home", str(home), "dream", "status", "--json"]) == 0
    status_data = json.loads(capsys.readouterr().out)
    assert status_data["active_dreams"] == 2
    assert status_data["watermark"] == "2026-12-22T12:01:00.000Z"
    assert status_data["pending_raw_events"] == 0

    # `btr dream reset --yes` clears `dreams` cleanly while preserving raw `sessions` & `events`!
    with MemoryStore(db_path) as store:
        before_sessions, before_events = store.stats()
    assert btr_main(["--home", str(home), "dream", "reset", "--yes", "--remove-artifacts"]) == 0
    reset_out = capsys.readouterr().out
    assert "Cleared 3 dream row(s)" in reset_out

    with MemoryStore(db_path) as store:
        after_sessions, after_events = store.stats()
        assert (after_sessions, after_events) == (before_sessions, before_events)
        assert store.active_dream_counts() == (0, 0)
    assert not (home / "dreams" / "artifacts").exists()
    # Scratch workdir is STILL preserved!
    assert (scratch_path / "wal_check.sh").is_file()


def test_awake_shell_does_not_expose_dream_on_path(tmp_path: Path) -> None:
    """Normal awake btr shells must never have the `dream` write shim on PATH."""
    home = tmp_path / "btr_home"
    home.mkdir()
    ensure_builtin_shims(home)
    env = build_shell_env(
        home=home,
        memory_db=home / "memory.db",
        session_dir=home / "sessions" / "s1",
    )
    assert not (home / "bin" / "dream").exists()
    assert "BTR_DREAM_RUN_ID" not in env
    proc = subprocess.run(
        [sys.executable, "-m", "btr.dream_cli", "put", "nope", "--title", "nope"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
