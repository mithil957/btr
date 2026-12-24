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
from .protocols import Provider, ShellExecutor, StreamingProvider
from .providers.base import ProviderError, ProviderTransientError
from .session import Session, session_dir_for
from .shell import build_shell_env
from .transcript import EditEvent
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

__all__ = [
    "TurnEngine",
    "format_session_header",
    "project_provider_items",
    "provider_shell_name_for_session",
]


def _item_prefix_token(item: TranscriptItem) -> str:
    if isinstance(item, UserItem):
        return f"user:{item.id}"
    if isinstance(item, AssistantItem):
        return f"assistant:{item.id}"
    if isinstance(item, ToolResultItem):
        return f"tool:{item.id}"
    if isinstance(item, HarnessNote):
        return f"harness:{item.id}"
    if isinstance(item, CustomItem):
        return f"custom:{item.role}"
    return ""


def _active_cache_fork_boundaries(session: Session, items: Sequence[TranscriptItem]) -> tuple[ForkBoundary, ...]:
    """Return active virtual `ForkBoundary` markers if *session*'s cached ancestor prefix is still intact."""
    origin_sid = session.meta.cache_origin_session_id
    boundaries = session.meta.fork_boundaries
    if not origin_sid or origin_sid == session.session_id or not boundaries:
        return ()
    if not items:
        return ()
    # If the model deleted/replaced item 0 of the inherited prefix, ancestor KV-cache is already invalidated.
    anchors = session.meta.fork_anchor_ids
    if anchors and not anchors[0].startswith("custom:") and _item_prefix_token(items[0]) != anchors[0]:
        return ()
    valid = tuple(b for b in boundaries if 0 < b.item_index <= len(items))
    return valid


def _format_fork_boundary_note(session: Session, shell: ShellExecutor, boundary: ForkBoundary) -> HarnessNote:
    target_session_dir = session_dir_for(session.home, boundary.session_id)
    target_workdir = Path(boundary.workdir) if boundary.workdir else session.workdir
    paths = shell.context_paths(
        workdir=target_workdir,
        session_dir=target_session_dir,
        memory_db=session.db_path,
        transcript_path=target_session_dir / "transcript.json",
    )
    lines = [
        f"[btr] forked from session {boundary.parent_id}; active session context is now:",
        f"session_id: {boundary.session_id}",
        f"workdir: {paths.workdir}",
    ]
    origin_shell = session.meta.cache_origin_shell or shell.shell_name
    boundary_shell = boundary.shell
    if not boundary_shell and boundary.session_id == session.session_id and shell.shell_name != origin_shell:
        boundary_shell = shell.shell_name
    if boundary_shell:
        lines.append(f"shell: {boundary_shell}")
    if boundary.git_branch or boundary.worktree_path:
        wt_parts: list[str] = []
        if boundary.git_branch:
            wt_parts.append(f"branch {boundary.git_branch}")
        if boundary.worktree_path:
            wt_parts.append(f"root {boundary.worktree_path}")
        lines.append(f"git_worktree: {' '.join(wt_parts)} (isolated git worktree)")
    lines.append(f"transcript_path: {paths.transcript_path}")
    if boundary.session_id == session.session_id and bool(getattr(shell, "is_readonly", False)):
        lines.append("sandbox: read-only (writes restricted to this branch's session/scratch directory)")
    return HarnessNote(id=f"h_fork_{boundary.session_id[:16]}", content="\n".join(lines))


def project_provider_items(
    session: Session,
    shell: ShellExecutor,
    items: Sequence[TranscriptItem],
) -> list[TranscriptItem]:
    """Project virtual fork-boundary notes onto *items* so forked sessions share byte-identical ancestor prefixes."""
    boundaries = _active_cache_fork_boundaries(session, items)
    if not boundaries:
        return list(items)
    by_index: dict[int, list[ForkBoundary]] = {}
    for b in boundaries:
        by_index.setdefault(b.item_index, []).append(b)
    projected: list[TranscriptItem] = []
    for idx, it in enumerate(items):
        if idx in by_index:
            for b in by_index[idx]:
                projected.append(_format_fork_boundary_note(session, shell, b))
        projected.append(it)
    if len(items) in by_index:
        for b in by_index[len(items)]:
            projected.append(_format_fork_boundary_note(session, shell, b))
    return projected


def provider_shell_name_for_session(session: Session, shell: ShellExecutor) -> str:
    """Return the shell name to embed in provider system prompts & tool schemas.

    For prefix-cache-preserving forks whose inherited ancestor prefix is still intact (e.g. a
    `--readonly` scout forked from a normal `bash -c` parent), pinning the provider's system-prompt
    and tool-schema shell description to `cache_origin_shell` prevents KV-cache invalidation before
    `items[fork_idx]`. The actual child shell & read-only sandbox notice are projected at the fork
    boundary by `project_provider_items()`.
    """
    active_bounds = _active_cache_fork_boundaries(session, session.transcript.items)
    if active_bounds and session.meta.cache_origin_shell:
        return session.meta.cache_origin_shell
    return shell.shell_name


def format_session_header(session: Session, shell: ShellExecutor) -> str:
    """Format the `[SESSION CONTEXT]` header using shell-mapped host<->guest paths.

    For prefix-cache-preserving forks whose inherited ancestor prefix is still intact, the top
    header stays pinned to the root ancestor (`cache_origin_session_id`) while `project_provider_items()`
    announces the active child `session_id` / `transcript_path` / `workdir` at the fork boundary.
    """
    active_bounds = _active_cache_fork_boundaries(session, session.transcript.items)
    if active_bounds:
        header_sid = session.meta.cache_origin_session_id
        header_workdir = Path(session.meta.cache_origin_workdir) if session.meta.cache_origin_workdir else session.workdir
        header_shell = session.meta.cache_origin_shell or shell.shell_name
        header_session_dir = session_dir_for(session.home, header_sid)
        header_transcript = header_session_dir / "transcript.json"
    else:
        header_sid = session.session_id
        header_workdir = session.workdir
        header_shell = shell.shell_name
        header_session_dir = session.session_dir
        header_transcript = session.transcript.path

    paths = shell.context_paths(
        workdir=header_workdir,
        session_dir=header_session_dir,
        memory_db=session.db_path,
        transcript_path=header_transcript,
    )
    lines = [
        "[SESSION CONTEXT]",
        f"session_id: {header_sid}",
        f"workdir: {paths.workdir}",
        f"shell: {header_shell}",
        f"transcript_path: {paths.transcript_path}",
        f"memory_db: {paths.memory_db}",
    ]
    if not active_bounds and (session.meta.git_branch or session.meta.worktree_path):
        wt_bits: list[str] = []
        if session.meta.git_branch:
            wt_bits.append(f"branch {session.meta.git_branch}")
        if session.meta.worktree_path:
            wt_bits.append(f"root {session.meta.worktree_path}")
        lines.append(f"git_worktree: {' '.join(wt_bits)}")
    total_dreams, scoped_dreams = session.active_dream_counts(workdir=header_workdir)
    if total_dreams > 0:
        if scoped_dreams > 0:
            lines.append(f"dreams: {total_dreams} active ({scoped_dreams} scoped to workdir)")
        else:
            lines.append(f"dreams: {total_dreams} active")
    return "\n".join(lines)


class TurnEngine:
    """Ring 1 ReAct state machine yielding typed `HarnessEvent`s.

    Exposes only two public operations: `run_turn(prompt)` and `cancel()`.
    Reads `(session.config, session.transcript)` before each turn and automatically
    resets the warm provider whenever `model` or `transcript` changed externally
    (e.g. via `session_ops.set_model`, `session_ops.rewind`, or manual file edits).
    """

    def __init__(
        self,
        *,
        session: Session,
        provider: Provider,
        shell: ShellExecutor,
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        self.session = session
        self.provider = provider
        self.shell = shell
        self._extra_env: dict[str, str] = dict(extra_env) if extra_env else {}
        self._need_reset = True
        self._has_called_provider = False
        self._model_synced = False
        self._synced_model: str | None = None
        self._synced_transcript_state: tuple[int, int, str] | None = None

    def cancel(self) -> None:
        """Best-effort immediate cancellation of any active provider call or shell subprocess."""
        self.provider.cancel()
        self.shell.cancel()

    def _transcript_fingerprint(self) -> tuple[int, int, str]:
        t = self.session.transcript
        n = len(t.items)
        return (t.version, n, t.prefix_digest(n))

    async def _sync_model_state(self) -> None:
        cfg_model = self.session.config.model
        if not self._model_synced:
            if self.provider.model != cfg_model:
                self.provider.set_model(cfg_model)
            self._synced_model = cfg_model
            self._model_synced = True
            return
        if cfg_model != self._synced_model:
            self.provider.set_model(cfg_model)
            if self._has_called_provider:
                await self.provider.close()
            self._need_reset = True
            self._synced_model = cfg_model

    async def _sync_before_turn(self) -> None:
        await self._sync_model_state()
        if self._synced_transcript_state is not None:
            synced_ver, synced_len, synced_prefix_sha = self._synced_transcript_state
            t = self.session.transcript
            prefix_intact = (
                t.version == synced_ver
                and len(t.items) >= synced_len
                and t.prefix_digest(synced_len) == synced_prefix_sha
            )
            if not prefix_intact:
                if self._has_called_provider:
                    await self.provider.close()
                self._need_reset = True
            self._synced_transcript_state = self._transcript_fingerprint()

    def _handle_edit(self, edit: EditEvent | None) -> HarnessEvent | None:
        if edit is None:
            return None
        if not edit.ok:
            stash_note = f" (rejected draft saved to {edit.rejected_path})" if edit.rejected_path else ""
            note = (
                f"[btr] transcript.json was edited but could not be parsed ({edit.error}); "
                f"keeping prior transcript{stash_note}."
            )
            self.session.transcript.append_harness_note(note)
            self.session.record_event(
                EventType.HARNESS_NOTE,
                role="harness",
                content=note,
                payload={"edit_error": edit.error, "rejected_path": edit.rejected_path},
            )
            return TranscriptEditErrorEvent(
                when=edit.when,
                error=edit.error,
                rejected_path=edit.rejected_path,
            )

        self.session.meta = replace(self.session.meta, transcript_edits=self.session.meta.transcript_edits + 1)
        self._need_reset = True
        kept = f"; kept {edit.tail_kept} current-turn item(s) after your edit" if edit.tail_kept else ""
        note = f"[btr] loaded your edited transcript.json ({edit.items_before} -> {edit.items_after} items{kept})."
        self.session.transcript.append_harness_note(note)
        self.session.record_event(
            EventType.TRANSCRIPT_EDIT,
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
        return TranscriptEditEvent(
            when=edit.when,
            items_before=edit.items_before,
            items_after=edit.items_after,
            tail_kept=edit.tail_kept,
            bytes_before=edit.bytes_before,
            bytes_after=edit.bytes_after,
        )

    def _record_usage(self, res: TurnResult) -> None:
        u = res.usage
        m = self.session.meta
        new_model = res.model if res.model else m.model
        pids = m.provider_session_ids
        pids_changed = False
        if res.provider_session_id and res.provider_session_id not in pids:
            pids = (*pids, res.provider_session_id)
            pids_changed = True
        model_changed = bool(res.model and m.model != res.model)

        ctx_tokens = u.context_tokens if u.context_tokens > 0 else u.input_tokens
        self.session.meta = replace(
            m,
            model_calls=m.model_calls + 1,
            last_context_tokens=ctx_tokens if ctx_tokens > 0 else m.last_context_tokens,
            input_tokens=m.input_tokens + u.input_tokens,
            cached_tokens=m.cached_tokens + u.cached_tokens,
            output_tokens=m.output_tokens + u.output_tokens,
            thinking_tokens=m.thinking_tokens + u.thinking_tokens,
            model=new_model,
            provider_session_ids=pids,
        )
        if model_changed or pids_changed:
            self.session.sync_memory_session()

    async def _handle_interrupt(self) -> None:
        repaired = self.session.transcript.repair_open_calls("[interrupted by the user before this finished]")
        note = "[btr] the user interrupted your previous turn."
        self.session.transcript.append_harness_note(note)
        self.session.record_event(
            EventType.HARNESS_NOTE,
            role="harness",
            content=note,
            payload={"interrupted_calls": repaired},
        )
        self.session.meta = replace(self.session.meta, status=SessionStatus.INTERRUPTED)
        await self.provider.close()
        self._need_reset = True
        self.session.transcript.save()
        self.session.save_state()

    def _allowed_attachment_roots(self) -> tuple[Path, ...] | None:
        roots_fn = getattr(self.shell, "allowed_attachment_roots", None)
        if callable(roots_fn):
            raw_roots = roots_fn(workdir=self.session.workdir, session_dir=self.session.session_dir)
            if isinstance(raw_roots, tuple):
                return tuple(Path(r).expanduser().resolve() for r in raw_roots)
        return None

    def _validate_host_attachment(self, att: Attachment, *, allowed_roots: tuple[Path, ...] | None) -> Attachment | None:
        if att.mime_type not in ALLOWED_ATTACHMENT_MIME_TYPES:
            return None
        try:
            resolved = Path(att.path).expanduser().resolve()
        except OSError:
            return None
        if allowed_roots is not None and not any(resolved.is_relative_to(root) for root in allowed_roots):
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
        allowed_roots = self._allowed_attachment_roots()
        for line in raw_text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                data = json.loads(s)
                if not isinstance(data, dict):
                    continue
                att = Attachment.from_dict(data)
            except ValueError:
                continue
            if callable(unmap_fn):
                mapped_host = unmap_fn(att.path)
                if mapped_host is None or not isinstance(mapped_host, (str, Path)):
                    self.session.append_log(f"blocked unmapped container attachment path: {att.path}")
                    continue
                att = replace(att, path=str(mapped_host))
            validated = self._validate_host_attachment(att, allowed_roots=allowed_roots)
            if validated is not None:
                out.append(validated)
        return tuple(out)

    def _items_for_provider(self) -> list[TranscriptItem]:
        allowed_roots = self._allowed_attachment_roots()
        base_items: list[TranscriptItem]
        if allowed_roots is None:
            base_items = list(self.session.transcript.items)
        else:
            base_items = []
            for item in self.session.transcript.items:
                if isinstance(item, ToolResultItem) and item.attachments:
                    safe_atts = tuple(
                        v
                        for att in item.attachments
                        if (v := self._validate_host_attachment(att, allowed_roots=allowed_roots)) is not None
                    )
                    if safe_atts != item.attachments:
                        base_items.append(replace(item, attachments=safe_atts))
                    else:
                        base_items.append(item)
                else:
                    base_items.append(item)
        return project_provider_items(self.session, self.shell, base_items)

    async def _step_provider_streaming(
        self,
        *,
        header: str,
        reset: bool,
    ) -> AsyncIterator[TextDeltaEvent | ThoughtDeltaEvent | TurnResult]:
        self._has_called_provider = True
        items = self._items_for_provider()
        if isinstance(self.provider, StreamingProvider):
            async for chunk in self.provider.stream_step(
                items,
                session_header=header,
                reset=reset,
            ):
                yield chunk
        else:
            yield await self.provider.step(
                items,
                session_header=header,
                reset=reset,
            )

    def _make_finished(self, status: str, response: str) -> RunFinishedEvent:
        m = self.session.meta
        if status == "done":
            return RunFinishedEvent(
                status="done",
                response=response,
                turns=m.turn,
                tool_calls=m.tool_calls,
                transcript_edits=m.transcript_edits,
            )
        if status == "stopped_max_turns":
            return RunFinishedEvent(
                status="stopped_max_turns",
                response=response,
                turns=m.turn,
                tool_calls=m.tool_calls,
                transcript_edits=m.transcript_edits,
            )
        return RunFinishedEvent(
            status="error",
            response=response,
            turns=m.turn,
            tool_calls=m.tool_calls,
            transcript_edits=m.transcript_edits,
        )

    def _flush_active_elapsed(self, active_t0: float) -> float:
        now = time.monotonic()
        delta = max(0.0, now - active_t0)
        self.session.meta = replace(
            self.session.meta,
            elapsed_s=round(self.session.meta.elapsed_s + delta, 3),
        )
        return now

    def _build_turn_shell_env(self) -> tuple[dict[str, str], Path]:
        """Refresh per-turn shell env so tools added under `$BTR_HOME/tools/` work on the next turn."""
        attachments_queue = self.session.state_dir / "pending_attachments.jsonl"
        shell_env = build_shell_env(
            home=self.session.home,
            memory_db=self.session.db_path,
            session_dir=self.session.session_dir,
            session_id=self.session.session_id,
            transcript_path=self.session.transcript.path,
            parent_session_id=self.session.meta.parent_id,
            scrub_secrets=self.session.config.env_scrub_secrets,
            extra_env=self._extra_env,
        )
        shell_env["BTR_ATTACHMENTS_FILE"] = str(attachments_queue)
        shell_env["BTR_PROVIDER_NAME"] = self.provider.name
        shell_env["BTR_PROVIDER_MULTIMODAL"] = (
            "1" if bool(getattr(self.provider, "supports_vision", False)) else "0"
        )
        return shell_env, attachments_queue

    async def _invoke_provider_with_recovery(
        self,
        *,
        header: str,
    ) -> AsyncIterator[
        TextDeltaEvent | ThoughtDeltaEvent | StreamResetEvent | TranscriptRollbackEvent | TurnResult
    ]:
        """Invoke the active provider with transient retry and post-edit transcript rollback recovery."""
        res: TurnResult | None = None
        streamed_any = False
        try:
            try:
                async for item in self._step_provider_streaming(header=header, reset=self._need_reset):
                    if isinstance(item, TurnResult):
                        res = item
                    else:
                        streamed_any = True
                        yield item
            except ProviderTransientError as exc:
                self.session.append_log(
                    f"transient provider error ({exc}); retrying without discarding transcript edit"
                )
                if streamed_any:
                    yield StreamResetEvent(reason=str(exc))
                    streamed_any = False
                self._need_reset = True
                res = None
                async for item in self._step_provider_streaming(header=header, reset=True):
                    if isinstance(item, TurnResult):
                        res = item
                    else:
                        streamed_any = True
                        yield item
            if res is None:
                raise ProviderTransientError("provider stream ended without a TurnResult")
            self._need_reset = False
            self.session.transcript.mark_accepted()
            yield res
        except ProviderError as exc:
            if (
                not isinstance(exc, ProviderTransientError)
                and self.session.transcript.edited_pending
                and self.session.transcript.rollback_to_last_good()
            ):
                if streamed_any:
                    yield StreamResetEvent(reason=str(exc))
                note = (
                    f"[btr] model call failed after transcript.json edit ({exc}); "
                    "restored last accepted transcript."
                )
                self.session.transcript.append_harness_note(note)
                self.session.transcript.save()
                self.session.record_event(
                    EventType.HARNESS_NOTE,
                    role="harness",
                    content=note,
                    payload={"rollback": True},
                )
                yield TranscriptRollbackEvent(error=str(exc))
                self._need_reset = True
                res = None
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

    async def _execute_tool_calls(
        self,
        tool_calls: Sequence[ToolCall],
        *,
        turn_num: int,
        shell_env: dict[str, str],
        attachments_queue: Path,
    ) -> AsyncIterator[ToolStartEvent | ToolEndEvent]:
        """Run model tool calls sequentially, enforcing timeout bounds and collecting view attachments."""
        for k, tc in enumerate(tool_calls, 1):
            self.session.meta = replace(self.session.meta, tool_calls=self.session.meta.tool_calls + 1)
            self.session.record_event(
                EventType.TOOL_CALL,
                role="assistant",
                content=f"{tc.description}: {tc.command}",
                payload=tc.to_dict(),
            )
            out_file = self.session.out_dir / f"t{turn_num:03d}_c{k}.txt"
            yield ToolStartEvent(index=k, call=tc, output_path=str(out_file))

            timeout_s = tc.timeout_s if tc.timeout_s is not None else self.session.config.shell_timeout_s
            if timeout_s < 1 or timeout_s > 86400:
                shown = f"shell: timeout_s must be between 1 and 86400, got {timeout_s}; command not run"
                self.session.transcript.append_tool_result(
                    tc.id, command=tc.command, exit_code=-1, output=shown
                )
                self.session.record_event(
                    EventType.TOOL_RESULT,
                    role="tool",
                    content=shown,
                    payload={"call_id": tc.id, "exit_code": -1},
                )
                yield ToolEndEvent(
                    index=k,
                    call=tc,
                    exit_code=-1,
                    duration_s=0.0,
                    killed=False,
                    output=shown,
                )
                continue

            with contextlib.suppress(OSError):
                attachments_queue.unlink(missing_ok=True)
            sr = await self.shell.run(
                tc.command,
                cwd=self.session.workdir,
                timeout_s=timeout_s,
                out_file=out_file,
                env=shell_env,
                max_chars=self.session.config.tool_output_max_chars,
            )
            atts = self._consume_pending_attachments(attachments_queue)
            self.session.transcript.append_tool_result(
                tc.id,
                command=tc.command,
                exit_code=sr.exit_code,
                output=sr.shown_output,
                output_path=sr.output_path,
                attachments=atts,
            )
            tool_payload: dict[str, object] = {
                "call_id": tc.id,
                "command": tc.command,
                "exit_code": sr.exit_code,
                "killed": sr.killed,
                "duration_s": round(sr.duration_s, 3),
                "full_chars": sr.full_chars,
                "output_path": sr.output_path,
            }
            if atts:
                tool_payload["attachments"] = [a.to_dict() for a in atts]
            self.session.record_event(
                EventType.TOOL_RESULT,
                role="tool",
                content=sr.full_text if sr.full_text else sr.shown_output,
                payload=tool_payload,
            )
            yield ToolEndEvent(
                index=k,
                call=tc,
                exit_code=sr.exit_code,
                duration_s=sr.duration_s,
                killed=sr.killed,
                output=sr.shown_output,
            )

    def _finalize_turn(self, *, turn_num: int, res: TurnResult) -> TurnDoneEvent:
        meter = self.session.status_line()
        if self.session.config.status_line:
            self.session.transcript.append_harness_note(meter)
        self.session.transcript.save()
        self.session.save_state()
        self.session.append_log(
            f"{meter} | {len(res.tool_calls)} tool(s) | {len(self.session.transcript.items)} items"
        )
        return TurnDoneEvent(
            turn=turn_num,
            meter=meter,
            tool_calls=len(res.tool_calls),
            usage=res.usage,
        )

    async def run_turn(self, prompt: str) -> AsyncIterator[HarnessEvent]:
        """Submit *prompt* and yield typed `HarnessEvent`s until completion, stop condition, or error."""
        if (
            self.session.meta.provider != self.provider.name
            or self.session.meta.shell != self.shell.shell_name
        ):
            self.session.update_meta(provider=self.provider.name, shell=self.shell.shell_name)
            self.session.sync_memory_session()

        await self._sync_before_turn()

        final_status: SessionStatus | None = None
        active_t0 = time.monotonic()

        try:
            between_ev = self._handle_edit(self.session.transcript.detect_and_load_edit("between_turns"))
            if between_ev is not None:
                yield between_ev

            self.session.transcript.append_user(prompt)
            self.session.record_event(EventType.USER, role="user", content=prompt)
            if not self.session.meta.title:
                first_line = prompt.strip().splitlines()[0][:120] if prompt.strip() else "btr session"
                self.session.meta = replace(self.session.meta, title=first_line)
                self.session.sync_memory_session()

            self.session.meta = replace(self.session.meta, status=SessionStatus.RUNNING)
            self.session.transcript.save()
            self.session.save_state()

            start_turn = self.session.meta.turn
            max_turns = self.session.config.max_turns
            empty_replies = 0

            while True:
                if self.session.meta.turn - start_turn >= max_turns:
                    final_status = SessionStatus.STOPPED_MAX_TURNS
                    active_t0 = self._flush_active_elapsed(active_t0)
                    self.session.meta = replace(self.session.meta, status=final_status)
                    self.session.save_state()
                    yield self._make_finished("stopped_max_turns", f"max_turns={max_turns} reached")
                    return

                before_ev = self._handle_edit(self.session.transcript.detect_and_load_edit("before_call"))
                if before_ev is not None:
                    yield before_ev

                await self._sync_model_state()
                shell_env, attachments_queue = self._build_turn_shell_env()

                turn_num = self.session.meta.turn + 1
                self.session.meta = replace(self.session.meta, turn=turn_num)
                yield ModelCallEvent(turn=turn_num, reset=self._need_reset)

                header = format_session_header(self.session, self.shell)
                res: TurnResult | None = None
                async for item in self._invoke_provider_with_recovery(header=header):
                    if isinstance(item, TurnResult):
                        res = item
                    else:
                        yield item
                if res is None:
                    raise ProviderTransientError("provider stream ended without a TurnResult")

                self._record_usage(res)

                if not res.tool_calls and not res.text.strip():
                    empty_replies += 1
                    if empty_replies >= 3:
                        err_msg = "model returned 3 consecutive empty responses with no tool calls"
                        final_status = SessionStatus.ERROR
                        self.session.record_event(EventType.ERROR, role="harness", content=err_msg)
                        self.session.meta = replace(self.session.meta, status=final_status)
                        self.session.save_state()
                        yield self._make_finished("error", err_msg)
                        return
                    self.session.append_log(f"empty reply ({empty_replies}/3); retrying")
                    continue
                empty_replies = 0

                if res.thoughts:
                    self.session.record_event(EventType.THINKING, role="assistant", content=res.thoughts)
                    yield ThoughtEvent(text=res.thoughts)
                if res.text:
                    self.session.record_event(
                        EventType.ASSISTANT,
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
                        yield ProgressEvent(text=res.text)

                self.session.transcript.append_assistant(res.text, res.tool_calls if res.tool_calls else None)
                self.provider.mark_synced(len(self._items_for_provider()))

                async for tool_ev in self._execute_tool_calls(
                    res.tool_calls,
                    turn_num=turn_num,
                    shell_env=shell_env,
                    attachments_queue=attachments_queue,
                ):
                    yield tool_ev

                mid_ev = self._handle_edit(self.session.transcript.detect_and_load_edit("mid_turn"))
                if mid_ev is not None:
                    yield mid_ev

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
