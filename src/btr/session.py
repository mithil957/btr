"""Ring 2 session storage, strict ID boundary validation, lifecycle locking, and crash recovery."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import IO, Any

from .config import Config, btr_home, ensure_home, load_config, memory_db_path, save_config, write_json_atomic
from .memory import MemoryReader, MemoryStore, utc_iso_from_timestamp, utc_now_iso
from .transcript import TranscriptManager
from .types import EventType, SessionMeta, SessionStatus, TranscriptItem

_SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
type SessionListing = list[dict[str, Any]]


class InvalidSessionIdError(ValueError):
    """Raised when a session ID or lookup query violates safe boundary rules."""


class SessionBusy(RuntimeError):
    """Raised when another `btr` process already holds the whole-session lock."""

    def __init__(
        self,
        session_id: str,
        *,
        holder_pid: int | None = None,
        acquired_at: str = "",
    ) -> None:
        self.session_id = session_id
        self.holder_pid = holder_pid
        self.acquired_at = acquired_at
        details: list[str] = []
        if holder_pid is not None:
            details.append(f"pid={holder_pid}")
        if acquired_at:
            details.append(f"since {acquired_at}")
        suffix = f" ({', '.join(details)})" if details else ""
        super().__init__(f"session {session_id} is already open in another btr process{suffix}")


def new_session_id() -> str:
    """Generate a unique sortable session identifier (`YYYYMMDD-HHMMSS-<6hex>`)."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def validate_session_id(session_id: str) -> str:
    """Validate that *session_id* is a safe single-segment identifier with zero path traversal."""
    if not isinstance(session_id, str):
        raise InvalidSessionIdError(f"session identifier must be a string, got {type(session_id).__name__}")
    sid = session_id.strip()
    if (
        not sid
        or sid in (".", "..")
        or "/" in sid
        or "\\" in sid
        or "\x00" in sid
        or ".." in sid
        or not _SAFE_SESSION_ID_RE.fullmatch(sid)
    ):
        raise InvalidSessionIdError(
            f"invalid session identifier {session_id!r} (must be a safe name inside sessions/)"
        )
    return sid


def session_dir_for(home: Path, session_id: str) -> Path:
    """Return the validated `<home>/sessions/<session_id>` directory, verifying containment."""
    sid = validate_session_id(session_id)
    sessions_root = (btr_home(home) / "sessions").resolve()
    candidate = (sessions_root / sid).resolve()
    if not candidate.is_relative_to(sessions_root) or candidate == sessions_root:
        raise InvalidSessionIdError(f"session identifier {session_id!r} escapes sessions directory")
    return candidate


def _read_lock_diagnostics(fh: IO[bytes]) -> tuple[int | None, str]:
    """Read `(pid, acquired_at)` diagnostics from an existing `session.lock` file handle."""
    try:
        fh.seek(0)
        raw = fh.read(4096).decode("utf-8", errors="replace").strip()
        if not raw:
            return None, ""
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None, ""
        raw_pid = data.get("pid")
        pid = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
        acquired_at = str(data.get("acquired_at") or "")
        return pid, acquired_at
    except (OSError, ValueError):
        return None, ""


class SessionLock:
    """Exclusive non-blocking whole-session file lock recording PID + ISO timestamp diagnostics."""

    def __init__(self, lock_path: Path, session_id: str) -> None:
        self.lock_path = lock_path
        self.session_id = session_id
        self._fh: IO[bytes] | None = None

    @property
    def locked(self) -> bool:
        return self._fh is not None

    def acquire(self) -> None:
        if self._fh is not None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Open append+read binary WITHOUT truncating so an existing holder's diagnostics remain readable.
        fh = self.lock_path.open("a+b")
        try:
            if sys.platform != "win32":
                import fcntl

                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pid, acquired_at = _read_lock_diagnostics(fh)
                    fh.close()
                    raise SessionBusy(self.session_id, holder_pid=pid, acquired_at=acquired_at) from None
            else:
                import msvcrt

                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write(b" ")
                    fh.flush()
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    pid, acquired_at = _read_lock_diagnostics(fh)
                    fh.close()
                    raise SessionBusy(self.session_id, holder_pid=pid, acquired_at=acquired_at) from None

            # Only write our PID + timestamp AFTER acquiring the lock!
            payload = (
                json.dumps(
                    {
                        "pid": os.getpid(),
                        "acquired_at": utc_now_iso(),
                        "session_id": self.session_id,
                    }
                )
                + "\n"
            ).encode("utf-8")
            fh.seek(0)
            fh.truncate(0)
            fh.write(payload)
            fh.flush()
            self._fh = fh
        except BaseException:
            if self._fh is None:
                with contextlib.suppress(OSError):
                    fh.close()
            raise

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            if sys.platform != "win32":
                import fcntl

                with contextlib.suppress(OSError):
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            else:
                import msvcrt

                with contextlib.suppress(OSError):
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            with contextlib.suppress(OSError):
                fh.close()

    def __enter__(self) -> SessionLock:
        self.acquire()
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


class Session:
    """An open, exclusively locked `btr` session handle owning disk state, transcript, and DB sink."""

    def __init__(
        self,
        *,
        home: Path,
        session_id: str,
        session_dir: Path,
        config: Config,
        meta: SessionMeta,
        transcript: TranscriptManager,
        store: MemoryStore | None,
        stack: contextlib.ExitStack,
        resumed: bool = False,
        recovered_from_crash: bool = False,
        memory_source: str = "btr",
        readonly: bool = False,
        db_path: Path | None = None,
    ) -> None:
        self.home = home
        self.session_id = session_id
        self.session_dir = session_dir
        self.state_dir = session_dir / ".state"
        self.log_dir = session_dir / "log"
        self.out_dir = self.log_dir / "outputs"
        self.config = config
        self.meta = meta
        self.transcript = transcript
        self.store = store
        self._db_path = db_path if db_path is not None else (store.db_path if store is not None else memory_db_path(home))
        self._stack = stack
        self.resumed = resumed
        self.recovered_from_crash = recovered_from_crash
        self.memory_source = memory_source.strip() or "btr"
        self.readonly = readonly
        self._closed = False

    @property
    def workdir(self) -> Path:
        return Path(self.meta.workdir).expanduser().resolve()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _require_writable(self, op: str) -> None:
        if self.readonly:
            raise RuntimeError(f"cannot perform {op} on read-only session snapshot {self.session_id!r}")

    def save_state(self) -> None:
        """Atomically persist `meta.json` and `<session_dir>/config.toml`."""
        self._require_writable("save_state")
        write_json_atomic(self.state_dir / "meta.json", self.meta.to_dict())
        save_config(self.session_dir / "config.toml", self.config, comment_none=False)

    def sync_memory_session(self) -> None:
        """Upsert this session's current metadata row into `memory.db`."""
        self._require_writable("sync_memory_session")
        if self.store is None:
            raise RuntimeError(f"cannot perform sync_memory_session without writable MemoryStore ({self.session_id!r})")
        merged_summary = {
            c.branch_session_id: {
                "mode": c.mode,
                "merged_items": c.merged_items,
                "merged_at": c.merged_at,
            }
            for c in self.meta.merged_branches
        }
        self.store.upsert_session(
            self.session_id,
            source=self.memory_source,
            cwd=str(self.workdir),
            title=self.meta.title,
            model=self.meta.model or self.config.model or "",
            parent_id=self.meta.parent_id,
            meta={
                "session_dir": str(self.session_dir),
                "provider": self.meta.provider,
                "shell": self.meta.shell,
                "provider_session_ids": list(self.meta.provider_session_ids),
                "turn": self.meta.turn,
                **({"fork_item_index": self.meta.fork_item_index} if self.meta.fork_item_index is not None else {}),
                **(
                    {"cache_origin_session_id": self.meta.cache_origin_session_id}
                    if self.meta.cache_origin_session_id
                    else {}
                ),
                **({"merged_branches": merged_summary} if merged_summary else {}),
                **({"worktree_path": self.meta.worktree_path} if self.meta.worktree_path else {}),
                **({"worktree_repo_root": self.meta.worktree_repo_root} if self.meta.worktree_repo_root else {}),
                **({"git_branch": self.meta.git_branch} if self.meta.git_branch else {}),
                **({"git_base_commit": self.meta.git_base_commit} if self.meta.git_base_commit else {}),
                **({"is_dream": True} if self.memory_source == "btr-dream" else {}),
            },
        )

    def update_meta(self, **changes: Any) -> SessionMeta:
        """Update immutable `SessionMeta` fields and persist atomically."""
        self._require_writable("update_meta")
        self.meta = replace(self.meta, **changes)
        self.save_state()
        return self.meta

    def update_config(self, **changes: Any) -> Config:
        """Update immutable `Config` fields and persist atomically."""
        self._require_writable("update_config")
        self.config = self.config.with_overrides(**changes)
        self.save_state()
        return self.config

    def record_event(
        self,
        event_type: EventType | str,
        *,
        role: str = "",
        content: str = "",
        payload: dict[str, Any] | None = None,
    ) -> int:
        """Append a live session event with atomic SQLite `seq` allocation (never drops events)."""
        self._require_writable("record_event")
        if self.store is None:
            raise RuntimeError(f"cannot perform record_event without writable MemoryStore ({self.session_id!r})")
        seq, _ = self.store.append_live_event(
            self.session_id,
            source=self.memory_source,
            event_type=str(event_type),
            role=role,
            content=content,
            payload=payload,
        )
        return seq

    def memory_stats(self) -> tuple[int, int]:
        """Return `(sessions_count, events_count)` currently stored in `memory.db`."""
        if self.store is not None:
            return self.store.stats()
        if not self._db_path.is_file():
            return (0, 0)
        try:
            with MemoryReader(self._db_path) as reader:
                return reader.stats()
        except (FileNotFoundError, sqlite3.Error):
            return (0, 0)

    def active_dream_counts(self, *, workdir: Path | str | None = None) -> tuple[int, int]:
        """Return `(total_active, scoped_active)` non-run dreams for this session's (or origin's) workdir."""
        target_wd = str(self.workdir) if workdir is None else str(workdir)
        if self.store is not None:
            return self.store.active_dream_counts(workdir=target_wd)
        if not self._db_path.is_file():
            return (0, 0)
        try:
            with MemoryReader(self._db_path) as reader:
                return reader.active_dream_counts(workdir=target_wd)
        except (FileNotFoundError, sqlite3.Error):
            return (0, 0)

    def related_sessions(self, *, limit: int = 10) -> dict[str, list[dict[str, Any]]]:
        """Return child forks and sibling branches linked via `parent_id` in `memory.db`."""
        if self.store is not None:
            return self.store.list_related_sessions(
                self.session_id,
                parent_id=self.meta.parent_id,
                source=self.memory_source,
                limit=limit,
            )
        if not self._db_path.is_file():
            return {"children": [], "siblings": []}
        try:
            with MemoryReader(self._db_path) as reader:
                return reader.list_related_sessions(
                    self.session_id,
                    parent_id=self.meta.parent_id,
                    source=self.memory_source,
                    limit=limit,
                )
        except (FileNotFoundError, sqlite3.Error):
            return {"children": [], "siblings": []}

    def session_tree(self, *, limit: int = 200) -> dict[str, Any]:
        """Return the full fork/merge lineage tree containing this session."""
        if self.store is not None:
            return self.store.session_tree(
                self.session_id,
                source=self.memory_source,
                limit=limit,
            )
        if not self._db_path.is_file():
            return {
                "focus_session_id": self.session_id,
                "roots": [],
                "nodes": {},
                "children": {},
                "total_nodes": 0,
                "truncated": False,
            }
        try:
            with MemoryReader(self._db_path) as reader:
                return reader.session_tree(
                    self.session_id,
                    source=self.memory_source,
                    limit=limit,
                )
        except (FileNotFoundError, sqlite3.Error):
            return {
                "focus_session_id": self.session_id,
                "roots": [],
                "nodes": {},
                "children": {},
                "total_nodes": 0,
                "truncated": False,
            }

    def append_log(self, message: str) -> None:
        """Append a timestamped diagnostic line to `<session_dir>/log/harness.log`."""
        line = f"{time.strftime('%H:%M:%S')} {message}\n"
        with (self.log_dir / "harness.log").open("a", encoding="utf-8") as f:
            f.write(line)

    def status_line(self) -> str:
        """Format the 1-line token, cache hit-rate, and active elapsed-time meter for this session."""
        m = self.meta
        elapsed_min = max(0.0, m.elapsed_s) / 60.0
        inp = m.input_tokens
        cached = m.cached_tokens
        pct = f", {round(cached / inp * 100)}%" if inp > 0 and cached > 0 else ""
        return (
            f"[btr] turn {m.turn} | context {m.last_context_tokens:,} tokens | "
            f"total in {inp:,} (cached {cached:,}{pct}) "
            f"out {m.output_tokens:,} | {elapsed_min:.1f} min elapsed"
        )

    def list_user_turns(self) -> list[tuple[int, str]]:
        """Return 1-based `(turn_number, preview)` pairs for user prompts in `transcript.json`."""
        return [(i + 1, preview) for i, (_, preview) in enumerate(self.transcript.user_turn_indices())]

    def append_transcript(
        self,
        items: Sequence[TranscriptItem],
        *,
        reason: str,
        event_type: EventType | str = EventType.HARNESS_NOTE,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Append items at the tail without mutating prior prefix, promote `last_good`, and log an event."""
        self._require_writable("append_transcript")
        self.transcript.append_items(items)
        self.record_event(event_type, role="harness", content=reason, payload=payload)
        self.save_state()

    def replace_transcript(
        self,
        items: Sequence[TranscriptItem],
        *,
        reason: str,
        event_type: EventType | str = EventType.HARNESS_NOTE,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Replace active transcript items, promote `last_good`, and log a harness event."""
        self._require_writable("replace_transcript")
        self.transcript.replace_items(items)
        self.record_event(event_type, role="harness", content=reason, payload=payload)
        self.save_state()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stack.close()

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class SessionStore:
    """Ring 2 storage & lookup manager for `<home>/sessions/` (imports zero providers/shells)."""

    def __init__(
        self,
        home: Path | str | None = None,
        *,
        store: MemoryStore | None = None,
        readonly: bool = False,
    ) -> None:
        raw_home = Path(home) if home is not None else None
        self.readonly = readonly
        self.home = btr_home(raw_home) if readonly else ensure_home(raw_home)
        self.sessions_dir = self.home / "sessions"
        self.db_path = memory_db_path(self.home)
        self._shared_store = store

    def resolve(self, query: str) -> str:
        """Resolve an exact session ID, prefix, or suffix safely inside `sessions/`."""
        clean = validate_session_id(query)
        exact = session_dir_for(self.home, clean)
        if exact.is_dir():
            return clean
        if not self.sessions_dir.is_dir():
            raise FileNotFoundError(f"session {query!r} not found")

        valid_dirs = [
            d.name
            for d in sorted(self.sessions_dir.iterdir())
            if d.is_dir() and _SAFE_SESSION_ID_RE.fullmatch(d.name) and ".." not in d.name
        ]
        matches = [name for name in valid_dirs if name.startswith(clean)]
        if not matches:
            matches = [name for name in valid_dirs if name.endswith(clean)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"ambiguous session identifier {query!r}; matches: {', '.join(matches[:5])}")
        raise FileNotFoundError(f"session {query!r} not found")

    def memory_stats(self) -> tuple[int, int]:
        """Return `(sessions_count, events_count)` read-only without creating `memory.db` if absent."""
        if self._shared_store is not None:
            return self._shared_store.stats()
        if not self.db_path.is_file():
            return (0, 0)
        try:
            with MemoryReader(self.db_path) as reader:
                return reader.stats()
        except (FileNotFoundError, sqlite3.Error):
            return (0, 0)

    def list(self, *, limit: int = 15) -> SessionListing:
        """Return recent saved `btr` sessions that still exist on disk, newest first."""
        return self.list_recent(limit=limit)

    def list_recent(self, *, limit: int = 15) -> SessionListing:
        """Return recent saved `btr` sessions that still exist on disk, newest first."""
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        if self._shared_store is not None:
            rows = self._shared_store.list_sessions(source="btr", limit=max(1, limit * 2))
        elif self.db_path.is_file():
            try:
                with MemoryReader(self.db_path) as reader:
                    rows = reader.list_sessions(source="btr", limit=max(1, limit * 2))
            except (FileNotFoundError, sqlite3.Error):
                rows = []
        else:
            rows = []

        for r in rows:
            sid = str(r["session_id"])
            try:
                sdir = session_dir_for(self.home, sid)
            except InvalidSessionIdError:
                continue
            if not sdir.is_dir():
                continue
            seen.add(sid)
            out.append(
                {
                    "session_id": sid,
                    "cwd": str(r["cwd"] or ""),
                    "title": str(r["title"] or ""),
                    "model": str(r["model"] or ""),
                    "parent_id": str(r["parent_id"] or ""),
                    "updated_at": str(r["updated_at"] or ""),
                }
            )
            if len(out) >= limit:
                return out

        if self.sessions_dir.is_dir() and len(out) < limit:
            extras: list[tuple[float, dict[str, Any]]] = []
            for d in self.sessions_dir.iterdir():
                if not d.is_dir() or d.name in seen:
                    continue
                try:
                    validate_session_id(d.name)
                except InvalidSessionIdError:
                    continue
                meta_file = d / ".state" / "meta.json"
                if not meta_file.is_file():
                    continue
                try:
                    m = json.loads(meta_file.read_text(encoding="utf-8"))
                    mtime = meta_file.stat().st_mtime
                except (OSError, ValueError):
                    continue
                extras.append(
                    (
                        mtime,
                        {
                            "session_id": d.name,
                            "cwd": str(m.get("workdir") or ""),
                            "title": str(m.get("title") or ""),
                            "model": str(m.get("model") or ""),
                            "parent_id": str(m.get("parent_id") or ""),
                            "updated_at": utc_iso_from_timestamp(mtime),
                        },
                    )
                )
            extras.sort(key=lambda x: x[0], reverse=True)
            for _, item in extras:
                out.append(item)
                if len(out) >= limit:
                    break
        return out

    def find_latest_for_cwd(self, workdir: Path) -> str | None:
        resolved_cwd = str(workdir.expanduser().resolve())
        if self._shared_store is not None:
            found = self._shared_store.find_latest_session_for_cwd(resolved_cwd)
            if found is not None:
                with contextlib.suppress(InvalidSessionIdError):
                    if session_dir_for(self.home, found).is_dir():
                        return found
        elif self.db_path.is_file():
            try:
                with MemoryReader(self.db_path) as reader:
                    found = reader.find_latest_session_for_cwd(resolved_cwd)
            except (FileNotFoundError, sqlite3.Error):
                found = None
            if found is not None:
                with contextlib.suppress(InvalidSessionIdError):
                    if session_dir_for(self.home, found).is_dir():
                        return found

        if not self.sessions_dir.is_dir():
            return None
        candidates: list[tuple[float, str]] = []
        for d in self.sessions_dir.iterdir():
            if not d.is_dir():
                continue
            try:
                validate_session_id(d.name)
            except InvalidSessionIdError:
                continue
            meta_file = d / ".state" / "meta.json"
            if not meta_file.is_file():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if str(meta.get("workdir") or "") == resolved_cwd:
                    candidates.append((meta_file.stat().st_mtime, d.name))
            except (OSError, ValueError):
                continue
        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][1]

    def create(
        self,
        config: Config | None = None,
        *,
        session_id: str | None = None,
        initial_items: Sequence[TranscriptItem] = (),
        parent_id: str = "",
        title: str = "",
        provider: str = "",
        shell: str = "",
        memory_source: str = "btr",
    ) -> Session:
        """Create, lock, initialize, and persist a brand-new `Session`."""
        if self.readonly:
            raise RuntimeError("cannot create session on a read-only SessionStore")
        sid = validate_session_id(session_id) if session_id is not None else new_session_id()
        sdir = session_dir_for(self.home, sid)
        cfg = config if config is not None else load_config(self.home)
        if cfg.workdir is None:
            cfg = cfg.with_overrides(workdir=str(Path.cwd().resolve()))
        assert cfg.workdir is not None

        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        try:
            sdir.mkdir(exist_ok=False)
        except FileExistsError:
            raise FileExistsError(f"session {sid!r} already exists: {sdir}") from None

        state_dir = sdir / ".state"
        log_dir = sdir / "log"
        out_dir = log_dir / "outputs"

        try:
            with contextlib.ExitStack() as stack:
                state_dir.mkdir(parents=True, exist_ok=True)
                stack.enter_context(SessionLock(state_dir / "session.lock", sid))
                log_dir.mkdir(parents=True, exist_ok=True)
                out_dir.mkdir(parents=True, exist_ok=True)

                store = self._shared_store if self._shared_store is not None else stack.enter_context(MemoryStore(self.db_path))
                transcript = TranscriptManager(sdir)
                if initial_items:
                    transcript.items = list(initial_items)
                    transcript.save(mark_good=True)

                meta = SessionMeta(
                    session_id=sid,
                    workdir=str(Path(cfg.workdir).expanduser().resolve()),
                    parent_id=parent_id,
                    title=title,
                    provider=provider,
                    shell=shell,
                    model=cfg.model or "",
                    t0=time.time(),
                    status=SessionStatus.IDLE,
                )
                sess = Session(
                    home=self.home,
                    session_id=sid,
                    session_dir=sdir,
                    config=cfg,
                    meta=meta,
                    transcript=transcript,
                    store=store,
                    stack=stack.pop_all(),
                    resumed=False,
                    recovered_from_crash=False,
                    memory_source=memory_source,
                )
                sess.sync_memory_session()
                sess.save_state()
                return sess
        except BaseException:
            shutil.rmtree(sdir, ignore_errors=True)
            raise

    def open(
        self,
        session_id: str,
        *,
        config_overrides: dict[str, Any] | None = None,
    ) -> Session:
        """Acquire the whole-session lock BEFORE any disk/DB mutation, load state, and recover crashed runs."""
        if self.readonly:
            raise RuntimeError("cannot open writable session on a read-only SessionStore")
        sid = validate_session_id(session_id)
        sdir = session_dir_for(self.home, sid)
        if not sdir.is_dir():
            raise FileNotFoundError(f"session {sid!r} not found")

        state_dir = sdir / ".state"
        log_dir = sdir / "log"
        out_dir = log_dir / "outputs"

        with contextlib.ExitStack() as stack:
            # Lock FIRST — before reading/modifying meta.json, config.toml, transcript.json, or memory.db.
            state_dir.mkdir(parents=True, exist_ok=True)
            stack.enter_context(SessionLock(state_dir / "session.lock", sid))
            log_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            cfg = load_config(self.home, sdir)
            if config_overrides:
                cfg = cfg.with_overrides(**config_overrides)

            meta_path = state_dir / "meta.json"
            loaded_meta: dict[str, Any] = {}
            if meta_path.is_file():
                try:
                    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(raw_meta, dict):
                        loaded_meta = raw_meta
                except (OSError, ValueError):
                    loaded_meta = {}

            resolved_workdir = cfg.workdir or str(loaded_meta.get("workdir") or Path.cwd().resolve())
            resolved_workdir = str(Path(resolved_workdir).expanduser().resolve())
            if cfg.workdir != resolved_workdir:
                cfg = cfg.with_overrides(workdir=resolved_workdir)

            meta = SessionMeta.from_dict({**loaded_meta, "session_id": sid, "workdir": resolved_workdir})
            if cfg.model is not None:
                meta = replace(meta, model=cfg.model)

            transcript = TranscriptManager(sdir)
            resumed = transcript.load_existing() or bool(loaded_meta)
            repaired = transcript.repair_open_calls("[btr: previous tool call interrupted before completion]")
            if repaired:
                transcript.append_harness_note(
                    f"[btr] {repaired} tool call(s) had no result from an interrupted run and received error results."
                )

            store = self._shared_store if self._shared_store is not None else stack.enter_context(MemoryStore(self.db_path))

            recovered_from_crash = meta.status == SessionStatus.RUNNING
            if recovered_from_crash:
                meta = replace(meta, status=SessionStatus.INTERRUPTED)
                recovery_note = (
                    "[btr] previous run ended unexpectedly while status was 'running'; recovered session as interrupted."
                )
                transcript.append_harness_note(recovery_note)
                transcript.save(mark_good=True)
            elif repaired:
                transcript.save(mark_good=True)

            sess = Session(
                home=self.home,
                session_id=sid,
                session_dir=sdir,
                config=cfg,
                meta=meta,
                transcript=transcript,
                store=store,
                stack=stack.pop_all(),
                resumed=resumed,
                recovered_from_crash=recovered_from_crash,
            )
            sess.sync_memory_session()
            if resumed and (not sess.meta.title or not sess.meta.parent_id):
                row = store.get_session(sid, source="btr")
                if row is not None:
                    new_title = sess.meta.title or str(row["title"] or "")
                    new_parent = sess.meta.parent_id or str(row["parent_id"] or "")
                    if new_title != sess.meta.title or new_parent != sess.meta.parent_id:
                        sess.meta = replace(sess.meta, title=new_title, parent_id=new_parent)
            if recovered_from_crash:
                sess.record_event(
                    EventType.HARNESS_NOTE,
                    role="harness",
                    content=(
                        "[btr] previous run ended unexpectedly while status was 'running'; "
                        "recovered session as interrupted."
                    ),
                    payload={"recovered_from_status": "running", "repaired_calls": repaired},
                )
            sess.save_state()
            return sess

    def open_readonly(
        self,
        session_id: str,
        *,
        config_overrides: dict[str, Any] | None = None,
    ) -> Session:
        """Load a non-locking read-only snapshot of an existing session without mutating disk or DB.

        Safe to call even while another `btr` process holds the session lock (e.g. an active agent
        running `btr fork` or `btr diff` against its own live `$BTR_SESSION_ID`).
        """
        sid = validate_session_id(session_id)
        sdir = session_dir_for(self.home, sid)
        if not sdir.is_dir():
            raise FileNotFoundError(f"session {sid!r} not found")

        state_dir = sdir / ".state"
        with contextlib.ExitStack() as stack:
            cfg = load_config(self.home, sdir)
            if config_overrides:
                cfg = cfg.with_overrides(**config_overrides)

            meta_path = state_dir / "meta.json"
            loaded_meta: dict[str, Any] = {}
            if meta_path.is_file():
                try:
                    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(raw_meta, dict):
                        loaded_meta = raw_meta
                except (OSError, ValueError):
                    loaded_meta = {}

            resolved_workdir = cfg.workdir or str(loaded_meta.get("workdir") or Path.cwd().resolve())
            resolved_workdir = str(Path(resolved_workdir).expanduser().resolve())
            if cfg.workdir != resolved_workdir:
                cfg = cfg.with_overrides(workdir=resolved_workdir)

            meta = SessionMeta.from_dict({**loaded_meta, "session_id": sid, "workdir": resolved_workdir})
            if cfg.model is not None:
                meta = replace(meta, model=cfg.model)

            transcript = TranscriptManager(sdir)
            resumed = transcript.load_existing() or bool(loaded_meta)

            # Keep open_readonly() strictly read-only: never open a writable MemoryStore (safe inside OS sandboxes).
            return Session(
                home=self.home,
                session_id=sid,
                session_dir=sdir,
                config=cfg,
                meta=meta,
                transcript=transcript,
                store=self._shared_store,
                stack=stack.pop_all(),
                resumed=resumed,
                recovered_from_crash=False,
                readonly=True,
                db_path=self.db_path,
            )
