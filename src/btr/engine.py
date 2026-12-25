"""Ring 1 2-verb ReAct kernel (`TurnEngine`): `run_turn(prompt) -> AsyncIterator[HarnessEvent]` and `cancel()`."""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from .events import (
    HarnessEvent,
    ModelCallEvent,
    ProgressEvent,
    RunFinishedEvent,
    StreamResetEvent,
    TextDeltaEvent,
    ThoughtDeltaEvent,
    ThoughtEvent,
    ToolEndEvent,
    ToolStartEvent,
    TranscriptEditErrorEvent,
    TranscriptEditEvent,
    TranscriptRollbackEvent,
    TurnDoneEvent,
)
from .models import resolve_model_spec
from .protocols import Provider, ShellExecutor, StreamingProvider
from .providers.base import ProviderError, ProviderTransientError
from .session import Session, session_dir_for
from .shell import build_shell_env
from .transcript import EditEvent, prefix_digest_of
from .types import (
    ALLOWED_ATTACHMENT_MIME_TYPES,
    AssistantItem,
    Attachment,
    CustomItem,
    EventType,
    ForkBoundary,
    HarnessNote,
    SessionStatus,
    ToolCall,
    ToolResultItem,
    TranscriptItem,
    TurnResult,
    UserItem,
)

__all__ = ["TurnEngine", "format_session_header", "project_provider_items", "provider_shell_name_for_session"]

_MAX_PARALLEL_TOOL_CALLS = 8
_CONTEXT_HIGH_WATER_RATIO = 0.80
_SERIAL_TOOL_MARKERS = ("transcript.json", "BTR_TRANSCRIPT", "btr fork", "btr fanout", "btr merge", "-m btr fork", "-m btr fanout", "-m btr merge", "ctx prune", "ctx edit")


def _needs_serial_execution(tool_calls: Sequence[ToolCall]) -> bool:
    return any(m in tc.command for tc in tool_calls for m in _SERIAL_TOOL_MARKERS)


def _item_prefix_token(item: TranscriptItem) -> str:
    if isinstance(item, (UserItem, AssistantItem, ToolResultItem, HarnessNote)):
        return f"{item.role}:{item.id}"
    if isinstance(item, CustomItem):
        return f"custom:{item.role}:id:{item.id}" if item.id else f"custom:{item.role}"
    return ""


def _active_cache_fork_boundaries(session: Session, items: Sequence[TranscriptItem]) -> tuple[ForkBoundary, ...]:
    origin_sid, boundaries = session.meta.cache_origin_session_id, session.meta.fork_boundaries
    if not origin_sid or origin_sid == session.session_id or not boundaries or not items:
        return ()
    anchors = session.meta.fork_anchor_ids
    for b in boundaries:
        if b.item_index <= 0 or b.item_index > len(items):
            return ()
        if b.prefix_sha:
            if prefix_digest_of(items, b.item_index) != b.prefix_sha:
                return ()
        elif anchors:
            for idx in range(min(len(anchors), b.item_index)):
                anc = anchors[idx]
                if anc.startswith("custom:"):
                    if not (isinstance(items[idx], CustomItem) and anc.startswith(f"custom:{items[idx].role}:")):
                        return ()
                elif _item_prefix_token(items[idx]) != anc:
                    return ()
        if b.item_index < len(items) and isinstance(items[b.item_index], ToolResultItem):
            return ()
    return boundaries


def _format_fork_boundary_note(session: Session, shell: ShellExecutor, boundary: ForkBoundary) -> HarnessNote:
    sdir = session_dir_for(session.home, boundary.session_id)
    paths = shell.context_paths(workdir=Path(boundary.workdir) if boundary.workdir else session.workdir, session_dir=sdir, memory_db=session.db_path, transcript_path=sdir / "transcript.json")
    origin_shell = session.meta.cache_origin_shell or shell.shell_name
    b_shell = boundary.shell or (shell.shell_name if boundary.session_id == session.session_id and shell.shell_name != origin_shell else "")
    wt = " ".join([*([f"branch {boundary.git_branch}"] if boundary.git_branch else []), *([f"root {boundary.worktree_path}"] if boundary.worktree_path else [])])
    lines = [
        f"[btr] forked from session {boundary.parent_id}; active session context is now:",
        f"session_id: {boundary.session_id}", f"workdir: {paths.workdir}",
        *([f"shell: {b_shell}"] if b_shell else []),
        *([f"git_worktree: {wt} (isolated git worktree)"] if wt else []),
        f"transcript_path: {paths.transcript_path}",
        *(["sandbox: read-only (writes restricted to this branch's session/scratch directory)"] if (boundary.session_id == session.session_id and bool(getattr(shell, "is_readonly", False))) else []),
    ]
    return HarnessNote(id=f"h_fork_{boundary.session_id[:16]}", content="\n".join(lines))


def project_provider_items(session: Session, shell: ShellExecutor, items: Sequence[TranscriptItem]) -> list[TranscriptItem]:
    if not (boundaries := _active_cache_fork_boundaries(session, items)):
        return list(items)
    by_idx: dict[int, list[ForkBoundary]] = {}
    for b in boundaries:
        by_idx.setdefault(b.item_index, []).append(b)
    out: list[TranscriptItem] = []
    for idx, it in enumerate(items):
        out.extend(_format_fork_boundary_note(session, shell, b) for b in by_idx.get(idx, ()))
        out.append(it)
    out.extend(_format_fork_boundary_note(session, shell, b) for b in by_idx.get(len(items), ()))
    return out


def provider_shell_name_for_session(session: Session, shell: ShellExecutor) -> str:
    if _active_cache_fork_boundaries(session, session.transcript.items) and session.meta.cache_origin_shell:
        return session.meta.cache_origin_shell
    return shell.shell_name


def format_session_header(session: Session, shell: ShellExecutor) -> str:
    active = _active_cache_fork_boundaries(session, session.transcript.items)
    if active:
        sid = session.meta.cache_origin_session_id
        wd = Path(session.meta.cache_origin_workdir) if session.meta.cache_origin_workdir else session.workdir
        sh_name = session.meta.cache_origin_shell or shell.shell_name
        sdir = session_dir_for(session.home, sid)
        tpath = sdir / "transcript.json"
    else:
        sid, wd, sh_name, sdir, tpath = session.session_id, session.workdir, shell.shell_name, session.session_dir, session.transcript.path
    paths = shell.context_paths(workdir=wd, session_dir=sdir, memory_db=session.db_path, transcript_path=tpath)
    lines = ["[SESSION CONTEXT]", f"session_id: {sid}", f"workdir: {paths.workdir}", f"shell: {sh_name}", f"transcript_path: {paths.transcript_path}", f"memory_db: {paths.memory_db}"]
    if not active and (wt := " ".join([*([f"branch {session.meta.git_branch}"] if session.meta.git_branch else []), *([f"root {session.meta.worktree_path}"] if session.meta.worktree_path else [])])):
        lines.append(f"git_worktree: {wt}")
    total_d, scoped_d = session.active_dream_counts(workdir=wd)
    if total_d > 0:
        lines.append(f"dreams: {total_d} active ({scoped_d} scoped to workdir)" if scoped_d > 0 else f"dreams: {total_d} active")
    return "\n".join(lines)


class TurnEngine:
    """Ring 1 2-verb ReAct state machine (`run_turn` + `cancel`)."""

    def __init__(self, *, session: Session, provider: Provider, shell: ShellExecutor, extra_env: Mapping[str, str] | None = None) -> None:
        self.session, self.provider, self.shell = session, provider, shell
        self._extra_env: dict[str, str] = dict(extra_env) if extra_env else {}
        self._need_reset = True
        self._has_called_provider = self._model_synced = False
        self._synced_model: str | None = None
        self._synced_transcript_state: tuple[int, int, str] | None = None

    def cancel(self) -> None:
        self.provider.cancel()
        self.shell.cancel()

    def _transcript_fingerprint(self) -> tuple[int, int, str]:
        t = self.session.transcript
        return (t.version, len(t.items), t.prefix_digest(len(t.items)))

    async def _sync_model_state(self) -> None:
        cfg_model = self.session.config.model
        if not self._model_synced:
            if self.provider.model != cfg_model:
                self.provider.set_model(cfg_model)
            self._synced_model, self._model_synced = cfg_model, True
        elif cfg_model != self._synced_model:
            self.provider.set_model(cfg_model)
            if self._has_called_provider:
                await self.provider.close()
            self._need_reset, self._synced_model = True, cfg_model

    async def _sync_before_turn(self) -> None:
        await self._sync_model_state()
        if self._synced_transcript_state is not None:
            ver, n, sha = self._synced_transcript_state
            t = self.session.transcript
            if not (t.version == ver and len(t.items) >= n and t.prefix_digest(n) == sha):
                if self._has_called_provider:
                    await self.provider.close()
                self._need_reset = True
            self._synced_transcript_state = self._transcript_fingerprint()

    def _handle_edit(self, edit: EditEvent | None) -> HarnessEvent | None:
        if edit is None:
            return None
        if not edit.ok:
            stash = f" (rejected draft saved to {edit.rejected_path})" if edit.rejected_path else ""
            note = f"[btr] transcript.json was edited but could not be parsed ({edit.error}); keeping prior transcript{stash}."
            self.session.transcript.append_harness_note(note)
            self.session.record_event(EventType.HARNESS_NOTE, role="harness", content=note, payload={"edit_error": edit.error, "rejected_path": edit.rejected_path})
            return TranscriptEditErrorEvent(when=edit.when, error=edit.error, rejected_path=edit.rejected_path)
        self.session.meta = replace(self.session.meta, transcript_edits=self.session.meta.transcript_edits + 1)
        self._need_reset = True
        kept = f"; kept {edit.tail_kept} current-turn item(s) after your edit" if edit.tail_kept else ""
        note = f"[btr] loaded your edited transcript.json ({edit.items_before} -> {edit.items_after} items{kept})."
        self.session.transcript.append_harness_note(note)
        self.session.record_event(EventType.TRANSCRIPT_EDIT, role="harness", content=note, payload={"when": edit.when, "items_before": edit.items_before, "items_after": edit.items_after, "tail_kept": edit.tail_kept, "bytes_before": edit.bytes_before, "bytes_after": edit.bytes_after})
        return TranscriptEditEvent(when=edit.when, items_before=edit.items_before, items_after=edit.items_after, tail_kept=edit.tail_kept, bytes_before=edit.bytes_before, bytes_after=edit.bytes_after)

    def _record_usage(self, res: TurnResult) -> None:
        u, m = res.usage, self.session.meta
        pids = (*m.provider_session_ids, res.provider_session_id) if (res.provider_session_id and res.provider_session_id not in m.provider_session_ids) else m.provider_session_ids
        ctx = u.context_tokens if u.context_tokens > 0 else u.input_tokens
        self.session.meta = replace(
            m, model_calls=m.model_calls + 1, last_context_tokens=ctx if ctx > 0 else m.last_context_tokens,
            input_tokens=m.input_tokens + u.input_tokens, cached_tokens=m.cached_tokens + u.cached_tokens,
            output_tokens=m.output_tokens + u.output_tokens, thinking_tokens=m.thinking_tokens + u.thinking_tokens,
            model=res.model or m.model, provider_session_ids=pids,
        )
        if (res.model and m.model != res.model) or pids != m.provider_session_ids:
            self.session.sync_memory_session()

    async def _handle_interrupt(self) -> None:
        repaired = self.session.transcript.repair_open_calls("[interrupted by the user before this finished]")
        note = "[btr] the user interrupted your previous turn."
        self.session.transcript.append_harness_note(note)
        self.session.record_event(EventType.HARNESS_NOTE, role="harness", content=note, payload={"interrupted_calls": repaired})
        self.session.meta = replace(self.session.meta, status=SessionStatus.INTERRUPTED)
        await self.provider.close()
        self._need_reset = True
        self.session.transcript.save()
        self.session.save_state()

    def _attachment_bounds(self) -> tuple[tuple[Path, ...] | None, tuple[Path, ...]]:
        allowed: tuple[Path, ...] | None = None
        if callable(fn := getattr(self.shell, "allowed_attachment_roots", None)) and isinstance(raw := fn(workdir=self.session.workdir, session_dir=self.session.session_dir), tuple):
            allowed = tuple(Path(r).expanduser().resolve() for r in raw)
        denied: list[Path] = []
        for p in getattr(self.shell, "deny_read_paths", ()) or ():
            with contextlib.suppress(OSError, TypeError):
                denied.append(Path(p).expanduser().resolve())
        return allowed, tuple(denied)

    def _validate_host_attachment(self, att: Attachment, *, allowed_roots: tuple[Path, ...] | None, denied_paths: tuple[Path, ...] = ()) -> Attachment | None:
        if att.mime_type not in ALLOWED_ATTACHMENT_MIME_TYPES:
            return None
        try:
            resolved = Path(att.path).expanduser().resolve()
        except OSError:
            return None
        if denied_paths and any(resolved.is_relative_to(d) for d in denied_paths):
            self.session.append_log(f"blocked attachment inside denied read path: {att.path}")
            return None
        if allowed_roots is not None and not any(resolved.is_relative_to(r) for r in allowed_roots):
            self.session.append_log(f"blocked attachment outside allowed roots: {att.path}")
            return None
        return replace(att, path=str(resolved)) if str(resolved) != att.path else att

    def _consume_pending_attachments(self, queue_path: Path) -> tuple[Attachment, ...]:
        if not queue_path.is_file():
            return ()
        try:
            raw_text = queue_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ()
        finally:
            with contextlib.suppress(OSError):
                queue_path.unlink(missing_ok=True)
        out: list[Attachment] = []
        unmap_fn = getattr(self.shell, "unmap_path", None)
        allowed, denied = self._attachment_bounds()
        for line in raw_text.splitlines():
            if not (s := line.strip()):
                continue
            try:
                data = json.loads(s)
                if not isinstance(data, dict):
                    continue
                att = Attachment.from_dict(data)
            except ValueError:
                continue
            if callable(unmap_fn):
                mapped = unmap_fn(att.path)
                if not isinstance(mapped, (str, Path)):
                    self.session.append_log(f"blocked unmapped container attachment path: {att.path}")
                    continue
                att = replace(att, path=str(mapped))
            if (v := self._validate_host_attachment(att, allowed_roots=allowed, denied_paths=denied)) is not None:
                out.append(v)
        return tuple(out)

    def _items_for_provider(self) -> list[TranscriptItem]:
        allowed, denied = self._attachment_bounds()
        if allowed is None and not denied:
            base = list(self.session.transcript.items)
        else:
            base = [
                replace(it, attachments=safe) if (isinstance(it, ToolResultItem) and it.attachments and (safe := tuple(v for a in it.attachments if (v := self._validate_host_attachment(a, allowed_roots=allowed, denied_paths=denied)) is not None)) != it.attachments) else it
                for it in self.session.transcript.items
            ]
        return project_provider_items(self.session, self.shell, base)

    async def _step_provider_streaming(self, *, header: str, reset: bool) -> AsyncIterator[TextDeltaEvent | ThoughtDeltaEvent | TurnResult]:
        self._has_called_provider = True
        items = self._items_for_provider()
        if isinstance(self.provider, StreamingProvider):
            async for chunk in self.provider.stream_step(items, session_header=header, reset=reset):
                yield chunk
        else:
            yield await self.provider.step(items, session_header=header, reset=reset)

    def _make_finished(self, status: str, response: str) -> RunFinishedEvent:
        m = self.session.meta
        st = status if status in ("done", "stopped_max_turns") else "error"
        return RunFinishedEvent(status=st, response=response, turns=m.turn, tool_calls=m.tool_calls, transcript_edits=m.transcript_edits)  # type: ignore[arg-type]

    def _flush_active_elapsed(self, active_t0: float) -> float:
        now = time.monotonic()
        self.session.meta = replace(self.session.meta, elapsed_s=round(self.session.meta.elapsed_s + max(0.0, now - active_t0), 3))
        return now

    def _build_turn_shell_env(self) -> tuple[dict[str, str], Path]:
        queue = self.session.state_dir / "pending_attachments.jsonl"
        env = build_shell_env(home=self.session.home, memory_db=self.session.db_path, session_dir=self.session.session_dir, session_id=self.session.session_id, transcript_path=self.session.transcript.path, parent_session_id=self.session.meta.parent_id, scrub_secrets=self.session.config.env_scrub_secrets, extra_env=self._extra_env)
        env.update(BTR_ATTACHMENTS_FILE=str(queue), BTR_PROVIDER_NAME=self.provider.name, BTR_PROVIDER_MULTIMODAL="1" if bool(getattr(self.provider, "supports_vision", False)) else "0")
        return env, queue

    async def _invoke_provider_with_recovery(self, *, header: str) -> AsyncIterator[TextDeltaEvent | ThoughtDeltaEvent | StreamResetEvent | TranscriptRollbackEvent | TurnResult]:
        res: TurnResult | None = None
        streamed = False
        try:
            try:
                async for item in self._step_provider_streaming(header=header, reset=self._need_reset):
                    if isinstance(item, TurnResult):
                        res = item
                    else:
                        streamed = True
                        yield item
            except ProviderTransientError as exc:
                self.session.append_log(f"transient provider error ({exc}); retrying without discarding transcript edit")
                if streamed:
                    yield StreamResetEvent(reason=str(exc))
                    streamed = False
                self._need_reset, res = True, None
                async for item in self._step_provider_streaming(header=header, reset=True):
                    if isinstance(item, TurnResult):
                        res = item
                    else:
                        streamed = True
                        yield item
            if res is None:
                raise ProviderTransientError("provider stream ended without a TurnResult")
            self._need_reset = False
            self.session.transcript.mark_accepted()
            yield res
        except ProviderError as exc:
            if not isinstance(exc, ProviderTransientError) and self.session.transcript.edited_pending and self.session.transcript.rollback_to_last_good():
                if streamed:
                    yield StreamResetEvent(reason=str(exc))
                note = f"[btr] model call failed after transcript.json edit ({exc}); restored last accepted transcript."
                self.session.transcript.append_harness_note(note)
                self.session.transcript.save()
                self.session.record_event(EventType.HARNESS_NOTE, role="harness", content=note, payload={"rollback": True})
                yield TranscriptRollbackEvent(error=str(exc))
                self._need_reset, res = True, None
                async for item in self._step_provider_streaming(header=header, reset=True):
                    if isinstance(item, TurnResult):
                        res = item
                    else:
                        yield item
                if res is None:
                    raise ProviderTransientError("provider stream ended without a TurnResult") from exc
                self._need_reset = False
                self.session.transcript.mark_accepted()
                yield res
            else:
                raise

    def _begin_tool_call(self, k: int, tc: ToolCall, turn_num: int) -> tuple[Path, ToolStartEvent]:
        self.session.meta = replace(self.session.meta, tool_calls=self.session.meta.tool_calls + 1)
        self.session.record_event(EventType.TOOL_CALL, role="assistant", content=f"{tc.description}: {tc.command}", payload=tc.to_dict())
        out_file = self.session.out_dir / f"t{turn_num:03d}_c{k}.txt"
        return out_file, ToolStartEvent(index=k, call=tc, output_path=str(out_file))

    async def _run_tool_cmd(self, tc: ToolCall, out_file: Path, env: dict[str, str], att_queue: Path) -> tuple[int, float, bool, str, str, int, str]:
        timeout_s = tc.timeout_s if tc.timeout_s is not None else self.session.config.shell_timeout_s
        if not (1 <= timeout_s <= 86400):
            shown = f"shell: timeout_s must be between 1 and 86400, got {timeout_s}; command not run"
            return (-1, 0.0, False, shown, shown, len(shown), "")
        with contextlib.suppress(OSError):
            att_queue.unlink(missing_ok=True)
        sr = await self.shell.run(tc.command, cwd=self.session.workdir, timeout_s=timeout_s, out_file=out_file, env=env, max_chars=self.session.config.tool_output_max_chars)
        return (sr.exit_code, sr.duration_s, sr.killed, sr.shown_output, sr.full_text or sr.shown_output, sr.full_chars, sr.output_path)

    def _finish_tool_call(self, k: int, tc: ToolCall, outcome: tuple[int, float, bool, str, str, int, str], att_queue: Path) -> ToolEndEvent:
        rc, dur, killed, shown, full_txt, full_chars, out_path = outcome
        atts = self._consume_pending_attachments(att_queue) if out_path else ()
        self.session.transcript.append_tool_result(tc.id, command=tc.command, exit_code=rc, output=shown, output_path=out_path, attachments=atts)
        payload: dict[str, object] = {"call_id": tc.id, "command": tc.command, "exit_code": rc, "killed": killed, "duration_s": round(dur, 3), "full_chars": full_chars, "output_path": out_path}
        if atts:
            payload["attachments"] = [a.to_dict() for a in atts]
        self.session.record_event(EventType.TOOL_RESULT, role="tool", content=full_txt, payload=payload)
        return ToolEndEvent(index=k, call=tc, exit_code=rc, duration_s=dur, killed=killed, output=shown)

    async def _execute_tool_calls(
        self, tool_calls: Sequence[ToolCall], *, turn_num: int, shell_env: dict[str, str],
        attachments_queue: Path, pending_edits: list[EditEvent] | None = None,
    ) -> AsyncIterator[ToolStartEvent | ToolEndEvent]:
        total = len(tool_calls)
        if total == 0:
            return
        if total > 1 and not _needs_serial_execution(tool_calls):
            self.session.transcript.flush_inflight()
            entries: list[tuple[int, ToolCall, Path, Path]] = []
            for k, tc in enumerate(tool_calls, 1):
                out_file, start_ev = self._begin_tool_call(k, tc, turn_num)
                aq = self.session.state_dir / f"pending_attachments_{turn_num}_{k}.jsonl"
                entries.append((k, tc, out_file, aq))
                yield start_ev
            sem = asyncio.Semaphore(_MAX_PARALLEL_TOOL_CALLS)

            async def _par(tc: ToolCall, of: Path, aq: Path) -> tuple[int, float, bool, str, str, int, str]:
                async with sem:
                    return await self._run_tool_cmd(tc, of, {**shell_env, "BTR_ATTACHMENTS_FILE": str(aq)}, aq)

            outcomes = await asyncio.gather(*(_par(tc, of, aq) for _, tc, of, aq in entries))
            for (k, tc, _, aq), outcome in zip(entries, outcomes, strict=True):
                yield self._finish_tool_call(k, tc, outcome, aq)
            return

        for k, tc in enumerate(tool_calls, 1):
            self.session.transcript.flush_inflight()
            out_file, start_ev = self._begin_tool_call(k, tc, turn_num)
            yield start_ev
            outcome = await self._run_tool_cmd(tc, out_file, shell_env, attachments_queue)
            yield self._finish_tool_call(k, tc, outcome, attachments_queue)
            if k < total and pending_edits is not None and (ed := self.session.transcript.detect_and_load_edit("mid_turn")) is not None:
                pending_edits.append(ed)

    def _context_high_water_warning(self) -> str:
        ctx_tok = self.session.meta.last_context_tokens
        if ctx_tok <= 0:
            return ""
        window = int(getattr(self.provider, "context_window", 0) or 0)
        if window <= 0:
            with contextlib.suppress(Exception):
                window = resolve_model_spec(self.provider.name, self.session.meta.model or self.session.config.model, home=self.session.home).context_window
        if window <= 0 or ctx_tok < int(window * _CONTEXT_HIGH_WATER_RATIO):
            return ""
        return f"[btr] warning: context at {(ctx_tok / window) * 100.0:.1f}% ({ctx_tok:,}/{window:,} tokens) — consider running `ctx prune` to free context."

    def _finalize_turn(self, *, turn_num: int, res: TurnResult) -> TurnDoneEvent:
        meter = self.session.status_line()
        ctx_warn = self._context_high_water_warning()
        if ctx_warn:
            self.session.append_log(ctx_warn)
        footer_parts = [*([meter] if self.session.config.status_line else []), *([ctx_warn] if ctx_warn else [])]
        if footer_parts:
            footer = "\n".join(footer_parts)
            folded = False
            if res.tool_calls:
                for idx in range(len(self.session.transcript.items) - 1, -1, -1):
                    if isinstance(it := self.session.transcript.items[idx], ToolResultItem):
                        sep = "\n" if it.output and not it.output.endswith("\n") else ""
                        self.session.transcript.items[idx] = replace(it, output=f"{it.output}{sep}{footer}")
                        folded = True
                        break
            if not folded:
                self.session.transcript.append_harness_note(footer)
        self.session.transcript.save()
        self.session.save_state()
        self.session.append_log(f"{meter} | {len(res.tool_calls)} tool(s) | {len(self.session.transcript.items)} items")
        return TurnDoneEvent(turn=turn_num, meter=f"{meter} | {ctx_warn}" if ctx_warn else meter, tool_calls=len(res.tool_calls), usage=res.usage)

    async def run_turn(self, prompt: str) -> AsyncIterator[HarnessEvent]:
        if self.session.meta.provider != self.provider.name or self.session.meta.shell != self.shell.shell_name:
            self.session.update_meta(provider=self.provider.name, shell=self.shell.shell_name)
            self.session.sync_memory_session()
        await self._sync_before_turn()

        final_status: SessionStatus | None = None
        active_t0 = time.monotonic()
        try:
            if (ev := self._handle_edit(self.session.transcript.detect_and_load_edit("between_turns"))) is not None:
                yield ev
            self.session.transcript.append_user(prompt)
            self.session.record_event(EventType.USER, role="user", content=prompt)
            if not self.session.meta.title:
                self.session.meta = replace(self.session.meta, title=prompt.strip().splitlines()[0][:120] if prompt.strip() else "btr session")
                self.session.sync_memory_session()
            self.session.meta = replace(self.session.meta, status=SessionStatus.RUNNING)
            self.session.transcript.save()
            self.session.save_state()

            start_turn, max_turns, empty_replies = self.session.meta.turn, self.session.config.max_turns, 0
            while True:
                if self.session.meta.turn - start_turn >= max_turns:
                    final_status = SessionStatus.STOPPED_MAX_TURNS
                    active_t0 = self._flush_active_elapsed(active_t0)
                    self.session.meta = replace(self.session.meta, status=final_status)
                    self.session.save_state()
                    yield self._make_finished("stopped_max_turns", f"max_turns={max_turns} reached")
                    return
                if (ev := self._handle_edit(self.session.transcript.detect_and_load_edit("before_call"))) is not None:
                    yield ev
                await self._sync_model_state()
                shell_env, att_queue = self._build_turn_shell_env()
                turn_num = self.session.meta.turn + 1
                self.session.meta = replace(self.session.meta, turn=turn_num)
                yield ModelCallEvent(turn=turn_num, reset=self._need_reset)

                res: TurnResult | None = None
                async for item in self._invoke_provider_with_recovery(header=format_session_header(self.session, self.shell)):
                    if isinstance(item, TurnResult):
                        res = item
                    else:
                        yield item
                if res is None:
                    raise ProviderTransientError("provider stream ended without a TurnResult")
                self._record_usage(res)

                is_trunc = res.finish_reason.strip().lower() in ("length", "max_tokens")
                if not res.tool_calls and not res.text.strip() and not is_trunc:
                    empty_replies += 1
                    if empty_replies >= 3:
                        err = "model returned 3 consecutive empty responses with no tool calls"
                        final_status = SessionStatus.ERROR
                        self.session.record_event(EventType.ERROR, role="harness", content=err)
                        self.session.meta = replace(self.session.meta, status=final_status)
                        self.session.save_state()
                        yield self._make_finished("error", err)
                        return
                    self.session.append_log(f"empty reply ({empty_replies}/3); retrying")
                    continue
                empty_replies = 0

                if res.thoughts:
                    self.session.record_event(EventType.THINKING, role="assistant", content=res.thoughts)
                    yield ThoughtEvent(text=res.thoughts)
                if res.text:
                    self.session.record_event(EventType.ASSISTANT, role="assistant", content=res.text, payload={"turn": turn_num, "input_tokens": res.usage.input_tokens, "cached_tokens": res.usage.cached_tokens, "output_tokens": res.usage.output_tokens, "thinking_tokens": res.usage.thinking_tokens, **({"finish_reason": res.finish_reason} if res.finish_reason else {})})
                    if res.tool_calls:
                        yield ProgressEvent(text=res.text)
                if res.text or res.tool_calls:
                    self.session.transcript.append_assistant(res.text, res.tool_calls or None)
                    self.provider.mark_synced(len(self._items_for_provider()))

                pending_edits: list[EditEvent] = []
                async for tev in self._execute_tool_calls(res.tool_calls, turn_num=turn_num, shell_env=shell_env, attachments_queue=att_queue, pending_edits=pending_edits):
                    yield tev
                if (fed := self.session.transcript.detect_and_load_edit("mid_turn")) is not None:
                    pending_edits.append(fed)
                for ed in pending_edits:
                    if (mev := self._handle_edit(ed)) is not None:
                        yield mev
                if is_trunc and not res.tool_calls:
                    note = "[btr] warning: output truncated at max_tokens"
                    self.session.transcript.append_harness_note(note)
                    self.session.record_event(EventType.HARNESS_NOTE, role="harness", content=note, payload={"truncated": True, "finish_reason": res.finish_reason})
                    self.session.append_log(f"output truncated (finish_reason={res.finish_reason})")

                active_t0 = self._flush_active_elapsed(active_t0)
                yield self._finalize_turn(turn_num=turn_num, res=res)
                if not res.tool_calls:
                    final_status = SessionStatus.IDLE
                    self.session.meta = replace(self.session.meta, status=final_status)
                    self.session.save_state()
                    yield self._make_finished("done", res.text)
                    return
        except (KeyboardInterrupt, asyncio.CancelledError):
            await self._handle_interrupt()
            final_status = SessionStatus.INTERRUPTED
            raise
        except GeneratorExit:
            if self.session.meta.status == SessionStatus.RUNNING:
                final_status = SessionStatus.INTERRUPTED
            raise
        except ProviderError as exc:
            final_status = SessionStatus.ERROR
            self.session.record_event(EventType.ERROR, role="harness", content=str(exc))
            self.session.meta = replace(self.session.meta, status=final_status)
            self.session.save_state()
            yield self._make_finished("error", str(exc))
            return
        except BaseException as exc:
            final_status = SessionStatus.ERROR
            with contextlib.suppress(Exception):
                self.session.record_event(EventType.ERROR, role="harness", content=f"Unhandled error: {exc}")
            raise
        finally:
            active_t0 = self._flush_active_elapsed(active_t0)
            if self.session.meta.status == SessionStatus.RUNNING or final_status is not None:
                self.session.meta = replace(self.session.meta, status=final_status or SessionStatus.ERROR)
                self.session.save_state()
            self._synced_transcript_state = self._transcript_fingerprint()
