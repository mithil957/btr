"""Regression tests for Ticket 05: session boundaries, path safety, whole-session locking, crash recovery, and atomic seq."""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

from btr.cli import _run_repl
from btr.cli import main as cli_main
from btr.config import Config, ensure_home, load_config, write_json_atomic
from btr.engine import TurnEngine
from btr.memory import MemoryReader, MemoryStore
from btr.providers.base import Provider, TurnResult, Usage
from btr.registry import create_shell
from btr.runtime import SessionRuntime
from btr.session import InvalidSessionIdError, SessionBusy, SessionStore, validate_session_id
from btr.types import HarnessNote, SessionStatus, TranscriptItem


class _SimpleProvider(Provider):
    name = "mock"

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        if self.error is not None:
            raise self.error
        return TurnResult(text="ok", tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5))


class TestSessionBoundariesAndLocking(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = ensure_home(self.root / "btr_home")
        self.workdir = self.root / "work"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_chain1_path_traversal_rejected_before_touching_filesystem(self) -> None:
        global_cfg_before = (self.home / "config.toml").read_text(encoding="utf-8")
        store = SessionStore(self.home)

        bad_ids = ["..", ".", "/tmp", "/etc/passwd", "../config.toml", "foo/bar", "a\\b", ".hidden", ""]
        for bad in bad_ids:
            with self.assertRaises(InvalidSessionIdError, msg=f"validate_session_id should reject {bad!r}"):
                validate_session_id(bad)
            with self.assertRaises(InvalidSessionIdError, msg=f"resolve should reject {bad!r}"):
                store.resolve(bad)
            with self.assertRaises(InvalidSessionIdError, msg=f"SessionRuntime should reject {bad!r}"):
                SessionRuntime.pending(
                    store=store,
                    config=Config(workdir=str(self.workdir)),
                    session_id=bad,
                    provider=_SimpleProvider(),
                )

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = cli_main(["--home", str(self.home), "--session", bad or "..", "-p", "hi"])
            self.assertEqual(rc, 1)
            self.assertIn("invalid session identifier", err_buf.getvalue().lower())

        # Global home config was untouched and no stray .state/log created in $BTR_HOME!
        self.assertEqual((self.home / "config.toml").read_text(encoding="utf-8"), global_cfg_before)
        self.assertFalse((self.home / ".state").exists())
        self.assertFalse((self.home / "log").exists())

        # Also verify `/resume ..` and `/resume /tmp` inside REPL are rejected safely.
        runtime = SessionRuntime.pending(
            store=store,
            config=Config(workdir=str(self.workdir)),
            provider=_SimpleProvider(),
        )
        orig_id = runtime.session_id
        inputs = iter(["/resume ..", "/resume /tmp", "/quit"])
        err_buf = io.StringIO()
        with (
            mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)),
            mock.patch("btr.cli._setup_readline"),
            contextlib.redirect_stderr(err_buf),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rc = _run_repl(runtime)
        self.assertEqual(rc, 0)
        self.assertIn("invalid session identifier", err_buf.getvalue().lower())
        self.assertEqual(runtime.session_id, orig_id)
        self.assertEqual((self.home / "config.toml").read_text(encoding="utf-8"), global_cfg_before)

    def test_chain2_whole_session_lock_prevents_clobbering_and_reports_pid_timestamp(self) -> None:
        # Create and close initial session with model-a.
        store = SessionStore(self.home)
        sess_init = store.create(Config(workdir=str(self.workdir), model="model-a"), session_id="sess-lock-1")
        sid = sess_init.session_id
        sess_init.close()

        # Re-open Session A (holds whole-session lock).
        with store.open(sid) as sess_a:
            self.assertEqual(sess_a.config.model, "model-a")

            # Attempt 1: SessionStore.open() with override fails BEFORE touching meta/config!
            with self.assertRaises(SessionBusy) as cm:
                store.open(sid, config_overrides={"model": "model-b"})
            self.assertEqual(cm.exception.holder_pid, os.getpid())
            self.assertTrue(cm.exception.acquired_at.endswith("Z"))
            self.assertIn(f"pid={os.getpid()}", str(cm.exception))

            # Attempt 2: SessionRuntime.open(session_id=sid, config_overrides=...) fails BEFORE touching disk!
            with self.assertRaises(SessionBusy) as cm2:
                SessionRuntime.open(
                    store=store,
                    session_id=sid,
                    config_overrides={"model": "model-b"},
                    provider=_SimpleProvider(),
                )
            self.assertIn(f"pid={os.getpid()}", str(cm2.exception))

            # Attempt 3: CLI exits with code 2 and clean diagnostics!
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = cli_main(["--home", str(self.home), "--session", sid, "--model", "model-b", "-p", "hi"])
            self.assertEqual(rc, 2)
            self.assertIn(f"pid={os.getpid()}", err_buf.getvalue())

            # Verify meta.json and config.toml on disk were NOT clobbered to "model-b"!
            disk_meta = json.loads((sess_a.state_dir / "meta.json").read_text(encoding="utf-8"))
            disk_cfg = load_config(self.home, sess_a.session_dir)
            self.assertEqual(disk_meta["model"], "model-a")
            self.assertEqual(disk_cfg.model, "model-a")

        # After ExitStack releases lock on close, another open succeeds cleanly!
        with store.open(sid, config_overrides={"model": "model-b"}) as sess_b:
            self.assertEqual(sess_b.config.model, "model-b")

    def test_chain2_cross_process_lock_reports_holder_pid(self) -> None:
        store = SessionStore(self.home)
        with store.create(Config(workdir=str(self.workdir)), session_id="sess-xproc"):
            pass

        holder_code = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "from btr.session import SessionStore\n"
            f"with SessionStore(Path({str(self.home)!r})).open('sess-xproc'):\n"
            "    print('LOCKED', flush=True)\n"
            "    sys.stdin.readline()\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", holder_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None and proc.stdin is not None
            ready = proc.stdout.readline().strip()
            self.assertEqual(ready, "LOCKED")

            with self.assertRaises(SessionBusy) as cm:
                store.open("sess-xproc")
            self.assertEqual(cm.exception.holder_pid, proc.pid)
            self.assertIn(f"pid={proc.pid}", str(cm.exception))
        finally:
            if proc.stdin:
                proc.stdin.write("release\n")
                proc.stdin.flush()
            proc.wait(timeout=5)

        # Once child process exits, lock is released cleanly.
        with store.open("sess-xproc") as reopened:
            self.assertEqual(reopened.session_id, "sess-xproc")

    def test_chain3_atomic_live_seq_never_drops_interleaved_events(self) -> None:
        store = SessionStore(self.home)

        async def _drive() -> str:
            with store.create(Config(workdir=str(self.workdir))) as session:
                engine = TurnEngine(session=session, provider=_SimpleProvider(), shell=create_shell())
                async for _ in engine.run_turn("Prompt 1"):
                    pass

                # Simulate another writer inserting events into memory.db for the same session while idle.
                with MemoryStore(self.home / "memory.db") as other_store:
                    seq_ext1, _ = other_store.append_live_event(
                        session.session_id, event_type="user", role="user", content="external_interleaved_prompt"
                    )
                    seq_ext2, _ = other_store.append_live_event(
                        session.session_id, event_type="assistant", role="assistant", content="external_interleaved_reply"
                    )
                    self.assertEqual(seq_ext2, seq_ext1 + 1)

                # Now engine submits a new prompt — atomic SQLite seq allocation must NOT collide or drop it!
                async for _ in engine.run_turn("PROMPT_3_CANARY_LOST_IN_MEMORY"):
                    pass
                return session.session_id

        sid = asyncio.run(_drive())

        with MemoryReader(self.home / "memory.db") as reader:
            hits = reader.search("PROMPT_3_CANARY_LOST_IN_MEMORY")
            self.assertEqual(len(hits["hits"]), 1)
            ext_hits = reader.search("external_interleaved_prompt")
            self.assertEqual(len(ext_hits["hits"]), 1)

            seqs = [
                r[0]
                for r in reader.query(
                    f"SELECT seq FROM events WHERE source = 'btr' AND session_id = '{sid}' ORDER BY seq"
                )["rows"]
            ]
            self.assertEqual(seqs, list(range(len(seqs))))

    def test_chain4_crash_recovery_from_running_to_interrupted_on_open(self) -> None:
        store = SessionStore(self.home)
        with store.create(Config(workdir=str(self.workdir)), session_id="sess-crash") as sess:
            sess.update_meta(status=SessionStatus.RUNNING)
            disk_before = json.loads((sess.state_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_before["status"], "running")

        # Re-open unlocked session stuck in "running" -> transitions to "interrupted" and logs recovery note.
        with store.open("sess-crash") as recovered:
            self.assertTrue(recovered.recovered_from_crash)
            self.assertEqual(recovered.meta.status, SessionStatus.INTERRUPTED)
            disk_after = json.loads((recovered.state_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_after["status"], "interrupted")
            self.assertTrue(
                any(isinstance(it, HarnessNote) and "recovered session as interrupted" in it.content for it in recovered.transcript.items)
            )

        with MemoryReader(self.home / "memory.db") as reader:
            hits = reader.search("recovered session as interrupted", session_id="sess-crash")
            self.assertGreaterEqual(len(hits["hits"]), 1)

    def test_chain4_unhandled_exception_in_turn_resets_status_in_finally(self) -> None:
        store = SessionStore(self.home)

        async def _trigger() -> str:
            with store.create(Config(workdir=str(self.workdir))) as session:
                engine = TurnEngine(
                    session=session,
                    provider=_SimpleProvider(error=RuntimeError("unexpected crash mid-turn")),
                    shell=create_shell(),
                )
                with self.assertRaises(RuntimeError):
                    async for _ in engine.run_turn("Trigger crash"):
                        pass
                disk_meta = json.loads((session.state_dir / "meta.json").read_text(encoding="utf-8"))
                self.assertEqual(disk_meta["status"], SessionStatus.ERROR.value)
                return session.session_id

        sid = asyncio.run(_trigger())

        with MemoryReader(self.home / "memory.db") as reader:
            hits = reader.search("unexpected crash mid-turn", session_id=sid)
            self.assertGreaterEqual(len(hits["hits"]), 1)

    def test_chain4_write_json_atomic_unique_temps_and_cleanup_on_failure(self) -> None:
        target = self.root / "atomic_test" / "state.json"

        # Same-process concurrent writes must never collide on temp filenames.
        def _writer(n: int) -> None:
            for k in range(15):
                write_json_atomic(target, {"thread": n, "step": k})

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_writer, i) for i in range(4)]
            for f in futs:
                f.result()

        parsed = json.loads(target.read_text(encoding="utf-8"))
        self.assertIn("thread", parsed)
        leftover_tmps = list(target.parent.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

        # Failure during os.replace cleans up the unique temp file.
        with (
            mock.patch("btr.config.os.replace", side_effect=OSError("simulated replace failure")),
            self.assertRaises(OSError),
        ):
            write_json_atomic(target, {"should": "fail"})
        self.assertEqual(list(target.parent.glob("*.tmp")), [])

    def test_session_store_create_refuses_to_overwrite_existing_session(self) -> None:
        store = SessionStore(self.home)
        with store.create(
            Config(workdir=str(self.workdir), model="model-original"),
            session_id="sess-no-overwrite",
            title="Original title",
        ):
            pass

        with self.assertRaises(FileExistsError):
            store.create(
                Config(workdir=str(self.workdir), model="model-clobber"),
                session_id="sess-no-overwrite",
                title="Clobbered title",
            )

        with store.open("sess-no-overwrite") as reopened:
            self.assertEqual(reopened.meta.title, "Original title")
            self.assertEqual(reopened.meta.model, "model-original")
            self.assertEqual(reopened.config.model, "model-original")

    def test_session_store_list_recent_filesystem_fallback_uses_canonical_utc_ms(self) -> None:
        store = SessionStore(self.home)
        fallback_dir = self.home / "sessions" / "sess-fs-fallback" / ".state"
        fallback_dir.mkdir(parents=True)
        meta_file = fallback_dir / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "session_id": "sess-fs-fallback",
                    "workdir": str(self.workdir),
                    "title": "Disk-only fallback",
                    "model": "gemini-4-neon",
                }
            ),
            encoding="utf-8",
        )
        # 2026-12-18T12:34:56.789Z
        fixed_ts = 1797597296.789
        os.utime(meta_file, (fixed_ts, fixed_ts))

        rows = store.list_recent(limit=10)
        matching = [r for r in rows if r["session_id"] == "sess-fs-fallback"]
        self.assertEqual(len(matching), 1)
        ts_val = matching[0]["updated_at"]
        self.assertRegex(ts_val, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
        self.assertEqual(ts_val, "2026-12-18T12:34:56.789Z")


if __name__ == "__main__":
    unittest.main()
