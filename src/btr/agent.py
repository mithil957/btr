"""Core FreeHand-style ReAct loop with editable transcript, meter, and lossless SQLite logging."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

from .config import Config, ensure_home, load_config, memory_db_path, save_config, write_json_atomic
from .memory import MemoryStore, utc_now_iso
from .protocols import Provider as ProviderProtocol
from .protocols import ShellExecutor as ShellExecutorProtocol
from .providers.agy import AgyProvider
from .providers.base import ProviderError, ProviderTransientError
from .providers.copilot import CopilotProvider
from .shell import build_shell_env, default_shell_executor
from .transcript import EditEvent, TranscriptManager
from .types import ProviderKind, TurnResult


def resolve_provider_name(pref: str | None = None) -> str:
    """Resolve `auto`, `agy`, or `copilot` to a concrete provider name."""
    name = (pref or "auto").strip().lower()
    if name in ("agy", "copilot"):
        return name
    if name != "auto":
        raise ValueError(f"Unknown provider {pref!r} (expected: auto, agy, copilot)")
    if os.name == "nt":
        if shutil.which("copilot"):
            return "copilot"
        if shutil.which("agy"):
            return "agy"
        return "copilot"
    if shutil.which("agy"):
        return "agy"
    if shutil.which("copilot"):
        return "copilot"
    return "agy"


class SessionBusy(RuntimeError):
    """Raised when another btr process holds the lock for this session directory."""


def new_session_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


class Agent:
    """Minimal ReAct loop: model decides strategy & context; harness executes shell & logs losslessly."""

    def __init__(
        self,
        *,
        workdir: Path | str | None = None,
        session_id: str | None = None,
        home: Path | str | None = None,
        provider_name: str | None = None,
        shell_name: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        max_turns: int | None = None,
        shell_timeout_s: int | None = None,
        provider_timeout_s: int | None = None,
        tool_output_max_chars: int | None = None,
        cleanup_sessions: bool | None = None,
        provider: ProviderProtocol | None = None,
        shell: ShellExecutorProtocol | None = None,
        store: MemoryStore | None = None,
        observer: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        self.home = ensure_home(Path(home) if home else None)
        self.session_id = session_id or new_session_id()
        self.session_dir = self.home / "sessions" / self.session_id
        self.state_dir = self.session_dir / ".state"
        self.log_dir = self.session_dir / "log"
        self.out_dir = self.log_dir / "outputs"

        cfg: Config = load_config(self.home, self.session_dir)
        overrides: dict[str, Any] = {}
        if workdir is not None:
            overrides["workdir"] = str(Path(workdir).expanduser().resolve())
        elif cfg.workdir is None:
            overrides["workdir"] = str(Path.cwd().resolve())
        if provider_name is not None:
            overrides["provider"] = provider_name
        if shell_name is not None:
            overrides["shell"] = shell_name
        if model is not None:
            overrides["model"] = model
        if reasoning_effort is not None:
            overrides["reasoning_effort"] = reasoning_effort
        if max_turns is not None:
            overrides["max_turns"] = max_turns
        if shell_timeout_s is not None:
            overrides["shell_timeout_s"] = shell_timeout_s
        if provider_timeout_s is not None:
            overrides["provider_timeout_s"] = provider_timeout_s
        if tool_output_max_chars is not None:
            overrides["tool_output_max_chars"] = tool_output_max_chars
        if cleanup_sessions is not None:
            overrides["cleanup_sessions"] = cleanup_sessions
        if overrides:
            cfg = cfg.with_overrides(**overrides)
        self.cfg: Config = cfg

        # Validate shell availability before creating session state or spending tokens.
        self.shell: ShellExecutorProtocol = shell if shell is not None else default_shell_executor(self.cfg.shell.value)
        self.shell.validate()

        for d in (self.state_dir, self.log_dir, self.out_dir):
            d.mkdir(parents=True, exist_ok=True)

        assert self.cfg.workdir is not None
        self.workdir = Path(self.cfg.workdir).expanduser().resolve()
        self.db_path = memory_db_path(self.home)
        self._owns_store = store is None
        self.store = store if store is not None else MemoryStore(self.db_path)
        self.transcript = TranscriptManager(self.session_dir)
        self.observer = observer

        if provider is not None:
            self.provider: ProviderProtocol = provider
            self._owns_provider = False
        else:
            resolved_provider = resolve_provider_name(self.cfg.provider.value)
            self.cfg = self.cfg.with_overrides(provider=ProviderKind(resolved_provider))
            if resolved_provider == "copilot":
                self.provider = CopilotProvider(
                    home=self.home,
                    model=self.cfg.model,
                    reasoning_effort=self.cfg.reasoning_effort.value if self.cfg.reasoning_effort else None,
                    cleanup_sessions=self.cfg.cleanup_sessions,
                    shell_name=self.shell.shell_name,
                    timeout_s=self.cfg.provider_timeout_s,
                )
            else:
                self.provider = AgyProvider(
                    home=self.home,
                    model=self.cfg.model,
                    cleanup_sessions=self.cfg.cleanup_sessions,
                    shell_name=self.shell.shell_name,
                )
            self._owns_provider = True

        self.meta: dict[str, Any] = {
            "session_id": self.session_id,
            "parent_id": "",
            "title": "",
            "workdir": str(self.workdir),
            "provider": self.provider.name,
            "shell": self.shell.shell_name,
            "model": self.cfg.model or "",
            "t0": time.time(),
            "elapsed_s": 0.0,
            "turn": 0,
            "model_calls": 0,
            "tool_calls": 0,
            "transcript_edits": 0,
            "last_context_tokens": 0,
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "status": "idle",
            "agy_conversation_ids": [],
            "provider_session_ids": [],
        }

        self._cancel = threading.Event()
        self._active_proc: subprocess.Popen[bytes] | None = None
        self._proc_lock = threading.Lock()
        self._next_seq = 0
        self._need_reset = True
        self._started = False

    def _emit(self, kind: str, **data: Any) -> None:
        if self.observer:
            with contextlib.suppress(Exception):
                self.observer(kind, data)

    def _log_file(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}\n"
        with (self.log_dir / "harness.log").open("a", encoding="utf-8") as f:
            f.write(line)

    @contextlib.contextmanager
    def _session_lock(self) -> Generator[None]:
        lock_path = self.state_dir / "session.lock"
        if sys.platform != "win32":
            import fcntl

            with lock_path.open("a+") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SessionBusy(f"session {self.session_id} is already running in another btr process") from None
                try:
                    yield
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)
            return
        if sys.platform == "win32":
            import msvcrt

            lock_path.parent.mkdir(parents=True, exist_ok=True)
            if not lock_path.exists() or lock_path.stat().st_size == 0:
                with contextlib.suppress(OSError):
                    lock_path.write_bytes(b"0")
            with lock_path.open("r+b") as f:
                f.seek(0)
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    raise SessionBusy(f"session {self.session_id} is already running in another btr process") from None
                try:
                    yield
                finally:
                    with contextlib.suppress(OSError):
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            return
        yield

    def _record_event(
        self,
        event_type: str,
        *,
        role: str = "",
        content: str = "",
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.store.append_event(
            self.session_id,
            self._next_seq,
            source="btr",
            event_type=event_type,
            role=role,
            content=content,
            payload=payload,
        )
        self._next_seq += 1

    def _save_meta(self) -> None:
        self.meta["elapsed_s"] = round(time.time() - float(self.meta["t0"]), 1)
        write_json_atomic(self.state_dir / "meta.json", self.meta)
        save_config(self.session_dir / "config.toml", self.cfg, comment_none=False)

    def _load_meta(self) -> bool:
        p = self.state_dir / "meta.json"
        if not p.is_file():
            return False
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self.meta.update(loaded)
                # Keep current CLI overrides for model/workdir if explicitly changed.
                self.meta["workdir"] = str(self.workdir)
                if self.cfg.model is not None:
                    self.meta["model"] = self.cfg.model
                return True
        except (OSError, ValueError):
            pass
        return False

    def start(self) -> bool:
        """Initialize or resume session state, config, transcript, and memory row."""
        if self._started:
            return False
        resumed = self._load_meta()
        if self.transcript.load_existing():
            resumed = True
        repaired = self.transcript.repair_open_calls("[btr: previous tool call interrupted before completion]")
        if repaired:
            self.transcript.append_harness_note(
                f"[btr] {repaired} tool call(s) had no result from an interrupted run and received error results."
            )
            self.transcript.save()

        self.store.upsert_session(
            self.session_id,
            source="btr",
            cwd=str(self.workdir),
            title=str(self.meta.get("title") or ""),
            model=str(self.meta.get("model") or self.cfg.model or ""),
            parent_id=str(self.meta.get("parent_id") or ""),
            started_at=utc_now_iso(),
            meta={
                "session_dir": str(self.session_dir),
                "provider": self.provider.name,
                "shell": self.shell.shell_name,
                "agy_conversation_ids": self.meta.get("agy_conversation_ids") or [],
                "provider_session_ids": self.meta.get("provider_session_ids") or [],
            },
        )
        # Backfill title/parent_id from memory.db if resuming an older session whose meta.json omitted them.
        if resumed and (not self.meta.get("title") or not self.meta.get("parent_id")):
            row = self.store.get_session(self.session_id, source="btr")
            if row is not None:
                if not self.meta.get("title") and row["title"]:
                    self.meta["title"] = str(row["title"])
                if not self.meta.get("parent_id") and row["parent_id"]:
                    self.meta["parent_id"] = str(row["parent_id"])
        self._next_seq = self.store.next_seq(self.session_id, "btr")
        self._need_reset = True
        self._started = True
        self._save_meta()
        return resumed

    def memory_stats(self) -> tuple[int, int]:
        """Return `(sessions_count, events_count)` currently stored in memory.db."""
        return self.store.stats()

    def rename(self, title: str) -> str:
        """Rename the active session in meta.json and memory.db."""
        clean = title.strip()
        if not clean:
            raise ValueError("session title cannot be empty")
        if not self._started:
            self.start()
        self.meta["title"] = clean
        self.store.upsert_session(
            self.session_id,
            source="btr",
            cwd=str(self.workdir),
            title=clean,
            model=str(self.meta.get("model") or self.cfg.model or ""),
            parent_id=str(self.meta.get("parent_id") or ""),
        )
        self._record_event("harness_note", role="harness", content=f"Renamed session to: {clean}", payload={"title": clean})
        self._save_meta()
        return clean

    def list_user_turns(self) -> list[tuple[int, str]]:
        """Return 1-based `(turn_number, preview)` pairs for user prompts in transcript.json."""
        return [(i + 1, preview) for i, (_, preview) in enumerate(self.transcript.user_turn_indices())]

    def rewind(self, turn_number_1based: int) -> dict[str, Any]:
        """Conversation-only rewind to before user turn N (lossless in memory.db; files untouched)."""
        if not self._started:
            self.start()
        turns = self.transcript.user_turn_indices()
        if not turns:
            raise ValueError("no user turns in transcript to rewind")
        if turn_number_1based < 1 or turn_number_1based > len(turns):
            raise ValueError(f"turn number must be between 1 and {len(turns)}")
        item_idx, _ = turns[turn_number_1based - 1]
        with self._session_lock():
            info = self.transcript.rewind_to(item_idx)
            self.provider.close()
            self._need_reset = True
            self._record_event(
                "rewind",
                role="harness",
                content=f"Rewound conversation before prompt #{turn_number_1based}: {info['rewound_prompt'][:200]}",
                payload={
                    "turn_number": turn_number_1based,
                    "item_index": item_idx,
                    "removed_items": info["removed_items"],
                    "remaining_items": info["remaining_items"],
                    "rewound_prompt": info["rewound_prompt"],
                },
            )
            self._save_meta()
        return {**info, "turn_number": turn_number_1based}

    def fork(self, title: str | None = None, *, provider: ProviderProtocol | None = None) -> Agent:
        """Clone the current conversation into a new independent session linked via parent_id."""
        if not self._started:
            self.start()
        new_id = new_session_id()
        new_dir = self.home / "sessions" / new_id
        (new_dir / ".state").mkdir(parents=True, exist_ok=True)
        (new_dir / "log" / "outputs").mkdir(parents=True, exist_ok=True)

        # Ensure latest transcript is flushed before cloning.
        if self.transcript.path.is_file():
            shutil.copyfile(self.transcript.path, new_dir / "transcript.json")
        else:
            write_json_atomic(new_dir / "transcript.json", self.transcript.to_payload())
        if self.transcript.last_good_path.is_file():
            shutil.copyfile(self.transcript.last_good_path, new_dir / ".state" / "transcript.last_good.json")
        else:
            shutil.copyfile(new_dir / "transcript.json", new_dir / ".state" / "transcript.last_good.json")

        save_config(new_dir / "config.toml", self.cfg, comment_none=False)
        base_title = str(self.meta.get("title") or self.session_id)
        fork_title = (title or "").strip() or f"{base_title} (fork)"
        fork_meta = dict(self.meta)
        fork_meta.update({
            "session_id": new_id,
            "parent_id": self.session_id,
            "title": fork_title,
            "t0": time.time(),
            "elapsed_s": 0.0,
            "status": "idle",
            "agy_conversation_ids": [],
            "provider_session_ids": [],
        })
        write_json_atomic(new_dir / ".state" / "meta.json", fork_meta)

        forked = Agent(
            workdir=self.workdir,
            session_id=new_id,
            home=self.home,
            provider_name=self.cfg.provider.value,
            shell_name=self.cfg.shell.value,
            model=self.cfg.model,
            reasoning_effort=self.cfg.reasoning_effort.value if self.cfg.reasoning_effort else None,
            max_turns=self.cfg.max_turns,
            shell_timeout_s=self.cfg.shell_timeout_s,
            provider_timeout_s=self.cfg.provider_timeout_s,
            tool_output_max_chars=self.cfg.tool_output_max_chars,
            cleanup_sessions=self.cfg.cleanup_sessions,
            provider=provider,
            shell=self.shell,
            observer=self.observer,
        )
        forked.start()
        forked._record_event(
            "session_fork",
            role="harness",
            content=f"Forked from session {self.session_id} ({len(forked.transcript.items)} items)",
            payload={
                "parent_session_id": self.session_id,
                "parent_turn": self.meta.get("turn", 0),
                "items_copied": len(forked.transcript.items),
            },
        )
        return forked

    def session_header(self) -> str:
        paths = self.shell.context_paths(
            workdir=self.workdir,
            session_dir=self.session_dir,
            memory_db=self.db_path,
            transcript_path=self.transcript.path,
        )
        return (
            "[SESSION CONTEXT]\n"
            f"session_id: {self.session_id}\n"
            f"workdir: {paths.workdir}\n"
            f"shell: {self.shell.shell_name}\n"
            f"transcript_path: {paths.transcript_path}\n"
            f"memory_db: {paths.memory_db}"
        )

    def status_line(self) -> str:
        m = self.meta
        elapsed_min = (time.time() - float(m["t0"])) / 60.0
        inp = int(m["input_tokens"])
        cached = int(m["cached_tokens"])
        pct = f", {round(cached / inp * 100)}%" if inp > 0 and cached > 0 else ""
        return (
            f"[btr] turn {m['turn']} | context {m['last_context_tokens']:,} tokens | "
            f"total in {inp:,} (cached {cached:,}{pct}) "
            f"out {m['output_tokens']:,} | {elapsed_min:.1f} min elapsed"
        )

    def _handle_edit(self, edit: EditEvent | None) -> None:
        if edit is None:
            return
        if not edit.ok:
            stash_note = f" (rejected draft saved to {edit.rejected_path})" if edit.rejected_path else ""
            note = (
                f"[btr] transcript.json was edited but could not be parsed ({edit.error}); "
                f"keeping prior transcript{stash_note}."
            )
            self.transcript.append_harness_note(note)
            self._record_event(
                "harness_note",
                role="harness",
                content=note,
                payload={"edit_error": edit.error, "rejected_path": edit.rejected_path},
            )
            self._emit("transcript_edit_error", error=edit.error, when=edit.when, rejected_path=edit.rejected_path)
            return

        self.meta["transcript_edits"] += 1
        self._need_reset = True
        kept = f"; kept {edit.tail_kept} current-turn item(s) after your edit" if edit.tail_kept else ""
        note = f"[btr] loaded your edited transcript.json ({edit.items_before} -> {edit.items_after} items{kept})."
        self.transcript.append_harness_note(note)
        self._record_event(
            "transcript_edit",
            role="harness",
            content=note,
            payload={
                "when": edit.when,
                "items_before": edit.items_before,
                "items_after": edit.items_after,
                "tail_kept": edit.tail_kept,
                "bytes_before": edit.bytes_before,
                "bytes_after": edit.bytes_after,
            },
        )
        self._emit(
            "transcript_edit",
            when=edit.when,
            items_before=edit.items_before,
            items_after=edit.items_after,
            bytes_before=edit.bytes_before,
            bytes_after=edit.bytes_after,
        )

    def _set_active_proc(self, proc: subprocess.Popen[bytes] | None) -> None:
        with self._proc_lock:
            self._active_proc = proc

    def cancel(self) -> None:
        self._cancel.set()
        self.provider.cancel()
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None:
            self.shell.kill_proc(proc)

    def switch_model(self, model: str | None) -> None:
        self.cfg = self.cfg.with_overrides(model=model)
        self.meta["model"] = self.cfg.model or ""
        self.provider.set_model(self.cfg.model)
        self._need_reset = True
        self._save_meta()

    def _call_provider_with_recovery(self) -> TurnResult:
        try:
            res = self.provider.step(
                self.transcript.items,
                session_header=self.session_header(),
                reset=self._need_reset,
            )
            self._need_reset = False
            self.transcript.mark_accepted()
            return res
        except ProviderTransientError as exc:
            # Retry transient failures once without discarding a valid pending transcript edit.
            self._log_file(f"transient provider error ({exc}); retrying without discarding transcript edit")
            self._need_reset = True
            res = self.provider.step(
                self.transcript.items,
                session_header=self.session_header(),
                reset=True,
            )
            self._need_reset = False
            self.transcript.mark_accepted()
            return res
        except ProviderError as exc:
            if self.transcript.edited_pending and self.transcript.rollback_to_last_good():
                note = (
                    f"[btr] model call failed after transcript.json edit ({exc}); "
                    "restored last accepted transcript."
                )
                self.transcript.append_harness_note(note)
                self.transcript.save()
                self._record_event("harness_note", role="harness", content=note, payload={"rollback": True})
                self._emit("transcript_rollback", error=str(exc))
                self._need_reset = True
                res = self.provider.step(
                    self.transcript.items,
                    session_header=self.session_header(),
                    reset=True,
                )
                self._need_reset = False
                self.transcript.mark_accepted()
                return res
            raise

    def _record_usage(self, res: TurnResult) -> None:
        u = res.usage
        m = self.meta
        m["model_calls"] += 1
        if u.input_tokens > 0:
            m["last_context_tokens"] = u.input_tokens
        m["input_tokens"] += u.input_tokens
        m["cached_tokens"] += u.cached_tokens
        m["output_tokens"] += u.output_tokens
        m["thinking_tokens"] += u.thinking_tokens

        session_dirty = False
        if res.model and m.get("model") != res.model:
            m["model"] = res.model
            session_dirty = True

        if res.provider_session_id:
            pids: list[str] = list(m.get("provider_session_ids") or [])
            if res.provider_session_id not in pids:
                pids.append(res.provider_session_id)
                m["provider_session_ids"] = pids
                session_dirty = True
            if self.provider.name == "agy":
                ids: list[str] = list(m.get("agy_conversation_ids") or [])
                if res.provider_session_id not in ids:
                    ids.append(res.provider_session_id)
                    m["agy_conversation_ids"] = ids
                    session_dirty = True

        if session_dirty:
            self.store.upsert_session(
                self.session_id,
                source="btr",
                cwd=str(self.workdir),
                model=str(m.get("model") or self.cfg.model or ""),
                meta={
                    "session_dir": str(self.session_dir),
                    "provider": self.provider.name,
                    "shell": self.shell.shell_name,
                    "agy_conversation_ids": list(m.get("agy_conversation_ids") or []),
                    "provider_session_ids": list(m.get("provider_session_ids") or []),
                },
            )

    def submit(self, user_text: str) -> tuple[str, str]:
        """Submit a user message and run the ReAct loop until final reply or stop condition."""
        if not self._started:
            self.start()
        self._cancel.clear()

        with self._session_lock():
            try:
                self._handle_edit(self.transcript.detect_and_load_edit("between_turns"))
                self.transcript.append_user(user_text)
                self._record_event("user", role="user", content=user_text)
                if not self.meta.get("title"):
                    first_line = user_text.strip().splitlines()[0][:120] if user_text.strip() else "btr session"
                    self.meta["title"] = first_line
                    self.store.upsert_session(
                        self.session_id,
                        source="btr",
                        cwd=str(self.workdir),
                        title=first_line,
                        model=str(self.meta.get("model") or self.cfg.model or ""),
                        parent_id=str(self.meta.get("parent_id") or ""),
                    )
                self.meta["status"] = "running"
                self.transcript.save()
                self._save_meta()

                status, reply = self._run_turn_loop()
            except KeyboardInterrupt:
                self._handle_interrupt()
                raise
            except ProviderError as exc:
                self.meta["status"] = "error"
                self._record_event("error", role="harness", content=str(exc))
                self._save_meta()
                return "error", str(exc)

            self.meta["status"] = "idle" if status == "done" else status
            self._save_meta()
            return status, reply

    def _handle_interrupt(self) -> None:
        repaired = self.transcript.repair_open_calls("[interrupted by the user before this finished]")
        note = "[btr] the user interrupted your previous turn."
        self.transcript.append_harness_note(note)
        self._record_event("harness_note", role="harness", content=note, payload={"interrupted_calls": repaired})
        self.meta["status"] = "idle"
        self.provider.close()
        self._need_reset = True
        self.transcript.save()
        self._save_meta()
        self._cancel.clear()

    def _run_turn_loop(self) -> tuple[str, str]:
        start_turn = int(self.meta["turn"])
        max_turns = self.cfg.max_turns
        empty_replies = 0

        shell_env = build_shell_env(
            home=self.home,
            memory_db=self.db_path,
            session_dir=self.session_dir,
            scrub_secrets=self.cfg.env_scrub_secrets,
        )

        while True:
            if self.meta["turn"] - start_turn >= max_turns:
                return "stopped_max_turns", f"max_turns={max_turns} reached"

            self._handle_edit(self.transcript.detect_and_load_edit("before_call"))
            self.meta["turn"] += 1
            turn_num = int(self.meta["turn"])
            self._emit("model_call", turn=turn_num, reset=self._need_reset)

            res = self._call_provider_with_recovery()
            self._record_usage(res)

            if not res.tool_calls and not res.text.strip():
                empty_replies += 1
                if empty_replies >= 3:
                    return "error", "model returned 3 consecutive empty responses with no tool calls"
                self._log_file(f"empty reply ({empty_replies}/3); retrying")
                continue
            empty_replies = 0

            if res.thoughts:
                self._record_event("thinking", role="assistant", content=res.thoughts)
                self._emit("assistant_thought", text=res.thoughts)
            if res.text:
                self._record_event(
                    "assistant",
                    role="assistant",
                    content=res.text,
                    payload={
                        "turn": turn_num,
                        "input_tokens": res.usage.input_tokens,
                        "cached_tokens": res.usage.cached_tokens,
                        "output_tokens": res.usage.output_tokens,
                        "thinking_tokens": res.usage.thinking_tokens,
                    },
                )
                if res.tool_calls:
                    self._emit("assistant_progress", text=res.text)

            self.transcript.append_assistant(res.text, res.tool_calls if res.tool_calls else None)
            self.provider.mark_synced(len(self.transcript.items))

            for k, tc in enumerate(res.tool_calls, 1):
                self.meta["tool_calls"] += 1
                self._record_event(
                    "tool_call",
                    role="assistant",
                    content=f"{tc.description}: {tc.command}",
                    payload=tc.to_dict(),
                )
                out_file = self.out_dir / f"t{turn_num:03d}_c{k}.txt"
                self._emit("tool_start", index=k, call=tc.to_dict(), output_path=str(out_file))

                timeout_s = tc.timeout_s if tc.timeout_s is not None else self.cfg.shell_timeout_s
                if timeout_s < 1 or timeout_s > 86400:
                    shown = f"shell: timeout_s must be between 1 and 86400, got {timeout_s}; command not run"
                    self.transcript.append_tool_result(tc.id, command=tc.command, exit_code=-1, output=shown)
                    self._record_event("tool_result", role="tool", content=shown, payload={"call_id": tc.id, "exit_code": -1})
                    self._emit("tool_end", index=k, call=tc.to_dict(), exit_code=-1, duration_s=0.0, output=shown)
                    continue

                sr = self.shell.run(
                    tc.command,
                    cwd=self.workdir,
                    timeout_s=timeout_s,
                    out_file=out_file,
                    env=shell_env,
                    max_chars=self.cfg.tool_output_max_chars,
                    cancel_event=self._cancel,
                    on_proc=self._set_active_proc,
                )
                self.transcript.append_tool_result(
                    tc.id,
                    command=tc.command,
                    exit_code=sr.exit_code,
                    output=sr.shown_output,
                    output_path=sr.output_path,
                )
                # Lossless full text archived in SQLite (even if middle-truncated in transcript.json).
                self._record_event(
                    "tool_result",
                    role="tool",
                    content=sr.full_text if sr.full_text else sr.shown_output,
                    payload={
                        "call_id": tc.id,
                        "command": tc.command,
                        "exit_code": sr.exit_code,
                        "killed": sr.killed,
                        "duration_s": round(sr.duration_s, 3),
                        "full_chars": sr.full_chars,
                        "output_path": sr.output_path,
                    },
                )
                self._emit(
                    "tool_end",
                    index=k,
                    call=tc.to_dict(),
                    exit_code=sr.exit_code,
                    duration_s=sr.duration_s,
                    killed=sr.killed,
                    output=sr.shown_output,
                )

            # Adopt mid-turn edits to transcript.json (preserving current turn's tail).
            self._handle_edit(self.transcript.detect_and_load_edit("mid_turn"))

            meter = self.status_line()
            if self.cfg.status_line:
                self.transcript.append_harness_note(meter)
            self.transcript.save()
            self._save_meta()
            self._log_file(f"{meter} | {len(res.tool_calls)} tool(s) | {len(self.transcript.items)} items")
            self._emit("turn_done", turn=turn_num, meter=meter, tool_calls=len(res.tool_calls))

            if not res.tool_calls:
                return "done", res.text

    def close(self, *, cleanup: bool = True) -> None:
        if self._owns_provider:
            if cleanup:
                self.provider.cleanup()
            else:
                self.provider.close()
        if self._owns_store:
            self.store.close()


def list_recent_sessions(home: Path, *, limit: int = 15) -> list[dict[str, Any]]:
    """Return recent saved `btr` sessions that still exist on disk, newest first."""
    sessions_dir = home / "sessions"
    db_path = memory_db_path(home)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    if db_path.is_file():
        with MemoryStore(db_path) as store:
            rows = store.list_sessions(source="btr", limit=max(1, limit * 2))
            for r in rows:
                sid = str(r["session_id"])
                if not (sessions_dir / sid).is_dir():
                    continue
                seen.add(sid)
                out.append(dict(r))
                if len(out) >= limit:
                    return out
    if sessions_dir.is_dir() and len(out) < limit:
        extras: list[tuple[float, dict[str, Any]]] = []
        for d in sessions_dir.iterdir():
            if not d.is_dir() or d.name in seen:
                continue
            meta_file = d / ".state" / "meta.json"
            if not meta_file.is_file():
                continue
            try:
                m = json.loads(meta_file.read_text(encoding="utf-8"))
                extras.append((
                    meta_file.stat().st_mtime,
                    {
                        "session_id": d.name,
                        "cwd": str(m.get("workdir") or ""),
                        "title": str(m.get("title") or ""),
                        "model": str(m.get("model") or ""),
                        "parent_id": str(m.get("parent_id") or ""),
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(meta_file.stat().st_mtime)),
                    },
                ))
            except (OSError, ValueError):
                continue
        extras.sort(key=lambda p: p[0], reverse=True)
        for _, item in extras[: max(0, limit - len(out))]:
            out.append(item)
    return out
