"""Ring 3 pure composable session workflows built strictly on Ring 2 (`SessionStore` + `Session`)."""
from __future__ import annotations

import collections
import contextlib
import datetime as _dt
import hashlib
import json
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, assert_never

from .ctx import parse_index_spec
from .memory import utc_now_iso
from .session import Session, SessionStore
from .types import (
    AssistantItem,
    CustomItem,
    EventType,
    ForkBoundary,
    HarnessNote,
    MergeCursor,
    ToolCall,
    ToolResultItem,
    TranscriptItem,
    UserItem,
)
from .worktree import (
    GitBranchDiff,
    GitIntegrateAction,
    GitIntegrateResult,
    WorktreeCleanupResult,
    WorktreeInfo,
    apply_worktree_patch,
    create_git_worktree,
    inspect_git_branch,
    merge_worktree_branch,
    remove_git_worktree,
)

__all__ = [
    "BranchDiff",
    "MergeMode",
    "MergeResult",
    "MultiMergeResult",
    "RewindResult",
    "diff_branch",
    "export_markdown",
    "fork",
    "merge",
    "merge_many",
    "rename",
    "resolve_export_path",
    "rewind",
    "set_model",
]

type MergeMode = Literal["squash", "pruned", "replay"]

_METER_NOTE_RE = re.compile(r"^\[btr\]\s+turn\s+\d+\s+\|\s+context\b")
_DEFAULT_PRUNE_MIN_CHARS = 500
_PRUNED_HEAD_CHARS = 240


@dataclass(slots=True, frozen=True, kw_only=True)
class MergeResult:
    """Outcome summary returned by `merge()`."""

    branch_session_id: str
    mode: MergeMode
    fork_item_index: int
    merged_items: int
    summary: str
    slice_start_index: int = 0
    incremental: bool = False
    dry_run: bool = False
    pruned_tool_outputs: int = 0
    stripped_meters: int = 0
    remapped_ids: int = 0
    est_tokens_added: int = 0
    git_result: GitIntegrateResult | None = None
    worktree_cleanup: WorktreeCleanupResult | None = None


@dataclass(slots=True, frozen=True, kw_only=True)
class BranchDiff:
    """Read-only comparison of a branch's post-fork / post-cursor divergence against a target session."""

    branch_session_id: str
    branch_title: str
    parent_id: str
    fork_item_index: int
    slice_start_index: int
    total_branch_items: int
    divergence_items: int
    pending_items: int
    already_merged: bool
    last_merged_mode: str
    last_merged_at: str
    user_turns: int
    assistant_turns: int
    tool_calls: int
    tool_results: int
    est_tokens_squash: int
    est_tokens_pruned: int
    est_tokens_replay: int
    replay_valid: bool
    replay_error: str
    preview_items: tuple[tuple[int, str, str], ...]
    default_summary: str
    git_diff: GitBranchDiff | None = None


@dataclass(slots=True, frozen=True, kw_only=True)
class MultiMergeResult:
    """Outcome summary returned by `merge_many()` (fan-in synthesis across multiple branches)."""

    merged: tuple[MergeResult, ...]
    skipped: tuple[tuple[str, str], ...]
    mode: MergeMode
    dry_run: bool = False
    est_tokens_added: int = 0


@dataclass(slots=True, frozen=True, kw_only=True)
class RewindResult:
    """Outcome summary returned by `rewind()`."""

    turn_number: int
    item_index: int
    removed_items: int
    remaining_items: int
    rewound_prompt: str


def _item_anchor_token(item: TranscriptItem) -> str:
    """Return a deterministic string identity token for *item* suitable for `meta.json` persistence."""
    match item:
        case UserItem(id=iid):
            return f"user:{iid}"
        case AssistantItem(id=iid):
            return f"assistant:{iid}"
        case ToolResultItem(id=iid):
            return f"tool:{iid}"
        case HarnessNote(id=iid):
            return f"harness:{iid}"
        case CustomItem(role=role, data=data):
            digest = hashlib.sha256(
                json.dumps(dict(data), sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            return f"custom:{role}:{digest}"
        case _ as unreachable:
            assert_never(unreachable)


def _estimate_items_tokens(items: Sequence[TranscriptItem]) -> int:
    if not items:
        return 0
    total_chars = sum(
        len(json.dumps(it.to_dict(), ensure_ascii=False, separators=(",", ":"))) for it in items
    )
    return max(1, total_chars // 4) if total_chars > 0 else 0


def _is_meter_note(item: TranscriptItem) -> bool:
    return isinstance(item, HarnessNote) and bool(_METER_NOTE_RE.match(item.content.strip()))


def _short_item_preview(item: TranscriptItem, limit: int = 90) -> str:
    match item:
        case UserItem(content=content):
            raw = content
        case AssistantItem(content=content, tool_calls=calls):
            parts = [content.strip()] if content.strip() else []
            if calls:
                descs = ", ".join(tc.description or tc.command for tc in calls[:2])
                more = f" (+{len(calls) - 2})" if len(calls) > 2 else ""
                parts.append(f"[{len(calls)} tool: {descs}{more}]")
            raw = " ".join(parts)
        case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out):
            first = out.strip().splitlines()[0] if out.strip() else ""
            head = f"call={cid} exit={rc}" + (f" $ {cmd}" if cmd else "")
            raw = f"{head} | {first}" if first else head
        case HarnessNote(content=content):
            raw = content
        case CustomItem(role=role, data=data):
            val = data.get("content")
            raw = val if isinstance(val, str) else f"[{role}] {json.dumps(dict(data), ensure_ascii=False)}"
        case _ as unreachable:
            assert_never(unreachable)
    flat = re.sub(r"\s+", " ", raw).strip()
    return flat if len(flat) <= limit else flat[: max(1, limit - 1)] + "…"


def rename(session: Session, title: str) -> str:
    """Set a non-empty human-readable title on *session* and persist to `meta.json` and `memory.db`."""
    clean = title.strip()
    if not clean:
        raise ValueError("session title cannot be empty")
    session.update_meta(title=clean)
    session.sync_memory_session()
    session.record_event(
        EventType.HARNESS_NOTE,
        role="harness",
        content=f"Renamed session to: {clean}",
        payload={"title": clean},
    )
    return clean


def set_model(session: Session, model: str | None) -> str | None:
    """Update *session*'s configured model slug (Ring 1 `TurnEngine` auto-resets on its next turn)."""
    clean: str | None
    if model is None:
        clean = None
    else:
        stripped = model.strip()
        clean = None if (not stripped or stripped.lower() in ("default", "none")) else stripped
    session.update_config(model=clean)
    session.update_meta(model=clean or "")
    session.sync_memory_session()
    return clean


def rewind(session: Session, turn_number_1based: int) -> RewindResult:
    """Conversation-only rewind before 1-based user prompt *turn_number_1based* (lossless in `memory.db`)."""
    turns = session.transcript.user_turn_indices()
    if not turns:
        raise ValueError("no user turns in transcript to rewind")
    if turn_number_1based < 1 or turn_number_1based > len(turns):
        raise ValueError(f"turn number must be between 1 and {len(turns)}")

    item_idx, _ = turns[turn_number_1based - 1]
    target = session.transcript.items[item_idx]
    rewound_prompt = target.content if isinstance(target, (UserItem, AssistantItem, HarnessNote)) else ""
    before_len = len(session.transcript.items)
    remaining = list(session.transcript.items[:item_idx])
    removed_count = before_len - len(remaining)

    meta_updates: dict[str, object] = {}
    if session.meta.fork_item_index is not None and item_idx < session.meta.fork_item_index:
        meta_updates["fork_item_index"] = item_idx
        meta_updates["fork_anchor_ids"] = tuple(_item_anchor_token(it) for it in remaining)
    if session.meta.fork_boundaries:
        kept_bounds = tuple(b for b in session.meta.fork_boundaries if b.item_index <= item_idx)
        if kept_bounds != session.meta.fork_boundaries:
            meta_updates["fork_boundaries"] = kept_bounds
        if not kept_bounds:
            meta_updates["cache_origin_session_id"] = ""
            meta_updates["cache_origin_workdir"] = ""
    if item_idx == 0 and (session.meta.cache_origin_session_id or session.meta.cache_origin_workdir):
        meta_updates["cache_origin_session_id"] = ""
        meta_updates["cache_origin_workdir"] = ""
        meta_updates["fork_boundaries"] = ()
    if meta_updates:
        session.update_meta(**meta_updates)

    session.replace_transcript(
        remaining,
        reason=f"Rewound conversation before prompt #{turn_number_1based}: {rewound_prompt[:200]}",
        event_type=EventType.REWIND,
        payload={
            "turn_number": turn_number_1based,
            "item_index": item_idx,
            "removed_items": removed_count,
            "remaining_items": len(remaining),
            "rewound_prompt": rewound_prompt,
        },
    )
    return RewindResult(
        turn_number=turn_number_1based,
        item_index=item_idx,
        removed_items=removed_count,
        remaining_items=len(remaining),
        rewound_prompt=rewound_prompt,
    )


def fork(
    store: SessionStore,
    session: Session,
    title: str | None = None,
    *,
    preserve_cache: bool = True,
    workdir: Path | str | None = None,
    shell_name: str | None = None,
    worktree: bool = False,
    worktree_branch: str | None = None,
    worktree_path: Path | str | None = None,
    copy_dirty: bool = False,
) -> Session:
    """Clone *session*'s current transcript and config into a new independent locked `Session`."""
    if worktree and workdir is not None:
        raise ValueError("cannot specify both explicit workdir and worktree=True")
    if (worktree_branch or worktree_path or copy_dirty) and not worktree:
        raise ValueError("worktree_branch/worktree_path/copy_dirty require worktree=True")

    base_title = session.meta.title or session.session_id
    fork_title = (title or "").strip() or f"{base_title} (fork)"

    wt_info: WorktreeInfo | None = None
    if worktree:
        wt_info = create_git_worktree(
            session.workdir,
            home=store.home,
            label=fork_title,
            branch_name=worktree_branch,
            worktree_path=Path(worktree_path) if worktree_path is not None else None,
            copy_dirty=copy_dirty,
        )

    forked: Session | None = None
    try:
        fork_cfg = session.config
        if wt_info is not None:
            fork_cfg = fork_cfg.with_overrides(workdir=str(wt_info.child_workdir))
        elif workdir is not None:
            fork_cfg = fork_cfg.with_overrides(workdir=str(Path(workdir).expanduser().resolve()))

        effective_shell = shell_name if shell_name is not None else session.meta.shell
        forked = store.create(
            fork_cfg,
            initial_items=session.transcript.items,
            parent_id=session.session_id,
            title=fork_title,
            provider=session.meta.provider,
            shell=effective_shell,
        )
        # If the source session was snapshotted mid-tool-call (e.g. an active agent self-forking via shell),
        # close any open tool calls ONLY in the newly created child copy so its transcript is API-valid
        # while keeping all preceding items byte-identical for prompt KV-cache reuse.
        repaired_calls = forked.transcript.repair_open_calls(
            "[btr: forked child branch during in-flight parent tool call]"
        )
        if repaired_calls:
            forked.transcript.save(mark_good=True)

        fork_item_index = len(forked.transcript.items)
        fork_anchors = tuple(_item_anchor_token(it) for it in forked.transcript.items)
        cache_origin_sid = ""
        cache_origin_wd = ""
        cache_origin_shell = ""
        fork_bounds: tuple[ForkBoundary, ...] = ()
        if preserve_cache and fork_item_index > 0:
            cache_origin_sid = session.meta.cache_origin_session_id or session.session_id
            cache_origin_wd = session.meta.cache_origin_workdir or str(session.workdir)
            cache_origin_shell = session.meta.cache_origin_shell or session.meta.shell
            inherited_bounds = tuple(
                b for b in session.meta.fork_boundaries if b.item_index <= fork_item_index
            )
            boundary_shell = effective_shell if (effective_shell and effective_shell != cache_origin_shell) else ""
            fork_bounds = (
                *inherited_bounds,
                ForkBoundary(
                    item_index=fork_item_index,
                    parent_id=session.session_id,
                    session_id=forked.session_id,
                    workdir=str(forked.workdir),
                    shell=boundary_shell,
                    git_branch=wt_info.git_branch if wt_info is not None else "",
                    worktree_path=str(wt_info.worktree_path) if wt_info is not None else "",
                ),
            )

        forked.update_meta(
            model=session.meta.model,
            fork_item_index=fork_item_index,
            fork_anchor_ids=fork_anchors,
            cache_origin_session_id=cache_origin_sid,
            cache_origin_workdir=cache_origin_wd,
            cache_origin_shell=cache_origin_shell,
            fork_boundaries=fork_bounds,
            worktree_path=str(wt_info.worktree_path) if wt_info is not None else "",
            worktree_repo_root=str(wt_info.repo_root) if wt_info is not None else "",
            git_branch=wt_info.git_branch if wt_info is not None else "",
            git_base_commit=wt_info.base_commit if wt_info is not None else "",
            turn=session.meta.turn,
            model_calls=session.meta.model_calls,
            tool_calls=session.meta.tool_calls,
            transcript_edits=session.meta.transcript_edits,
            last_context_tokens=session.meta.last_context_tokens,
            input_tokens=session.meta.input_tokens,
            cached_tokens=session.meta.cached_tokens,
            output_tokens=session.meta.output_tokens,
            thinking_tokens=session.meta.thinking_tokens,
        )
        forked.sync_memory_session()
        forked.record_event(
            EventType.SESSION_FORK,
            role="harness",
            content=f"Forked from session {session.session_id} ({len(forked.transcript.items)} items)",
            payload={
                "parent_session_id": session.session_id,
                "parent_turn": session.meta.turn,
                "fork_item_index": fork_item_index,
                "fork_anchor_count": len(fork_anchors),
                "cache_origin_session_id": cache_origin_sid,
                "items_copied": len(forked.transcript.items),
                **(
                    {
                        "worktree_path": str(wt_info.worktree_path),
                        "worktree_repo_root": str(wt_info.repo_root),
                        "git_branch": wt_info.git_branch,
                        "git_base_commit": wt_info.base_commit,
                        "copied_dirty": wt_info.copied_dirty,
                    }
                    if wt_info is not None
                    else {}
                ),
            },
        )
        return forked
    except BaseException:
        if forked is not None:
            forked.close()
        if wt_info is not None:
            with contextlib.suppress(Exception):
                remove_git_worktree(
                    wt_info.worktree_path,
                    repo_root=wt_info.repo_root,
                    git_branch=wt_info.git_branch,
                    force=True,
                    delete_branch=True,
                    home=store.home,
                )
        raise


def _common_prefix_len(left: Sequence[TranscriptItem], right: Sequence[TranscriptItem]) -> int:
    n = min(len(left), len(right))
    i = 0
    while i < n and _item_anchor_token(left[i]) == _item_anchor_token(right[i]):
        i += 1
    return i


def _resolve_fork_point(target: Session, branch: Session) -> int:
    """Resolve the post-fork boundary index in *branch* resilient to edits, pruning, and multi-hop forks."""
    branch_items = branch.transcript.items
    target_items = target.transcript.items
    anchors = branch.meta.fork_anchor_ids
    recorded = branch.meta.fork_item_index

    # 1. Direct child with recorded item anchors: immune to prefix pruning/deletions on either side.
    if branch.meta.parent_id == target.session_id and anchors:
        anchor_set = set(anchors)
        last_match = -1
        for i, it in enumerate(branch_items):
            if _item_anchor_token(it) in anchor_set:
                last_match = i
        return last_match + 1

    # 2. Non-direct relation (sibling, grandchild, or ancestor): find LCA boundary via shared item anchors.
    if target_items:
        target_anchors = {_item_anchor_token(it) for it in target_items}
        last_shared = -1
        for i, it in enumerate(branch_items):
            if _item_anchor_token(it) in target_anchors:
                last_shared = i
        if last_shared >= 0:
            # Skip any synthetic fork-closure ToolResultItems (recorded in branch's own fork_anchor_ids)
            # that close an already-shared pre-fork AssistantItem tool call.
            if anchors:
                anchor_set = set(anchors)
                shared_call_ids = {
                    tc.id
                    for it in branch_items[: last_shared + 1]
                    if isinstance(it, AssistantItem)
                    for tc in it.tool_calls
                    if tc.id
                }
                while last_shared + 1 < len(branch_items):
                    nxt = branch_items[last_shared + 1]
                    if (
                        isinstance(nxt, ToolResultItem)
                        and nxt.call_id in shared_call_ids
                        and _item_anchor_token(nxt) in anchor_set
                    ):
                        last_shared += 1
                    else:
                        break
            return last_shared + 1

    # 3. Target was pruned completely (no shared items): fall back to branch's own recorded anchors.
    if anchors:
        anchor_set = set(anchors)
        last_match = -1
        for i, it in enumerate(branch_items):
            if _item_anchor_token(it) in anchor_set:
                last_match = i
        return last_match + 1

    # 4. Legacy v0.3/v0.4 branch without `fork_anchor_ids`.
    lcp = _common_prefix_len(target_items, branch_items)
    if branch.meta.parent_id == target.session_id and recorded is not None:
        clamped = min(recorded, len(branch_items))
        if lcp == 0 or lcp >= clamped:
            return clamped
    return lcp


def _find_merge_cursor(target: Session, branch_id: str) -> MergeCursor | None:
    for cur in target.meta.merged_branches:
        if cur.branch_session_id == branch_id:
            return cur
    return None


def _upsert_merge_cursor(target: Session, cursor: MergeCursor) -> None:
    updated = [c for c in target.meta.merged_branches if c.branch_session_id != cursor.branch_session_id]
    updated.append(cursor)
    target.update_meta(merged_branches=tuple(updated))
    target.sync_memory_session()


def _resolve_merge_slice(
    target: Session,
    branch: Session,
    *,
    force: bool = False,
) -> tuple[int, int, bool, MergeCursor | None]:
    """Return `(fork_idx, slice_start, is_incremental, prior_cursor)` for merging *branch* into *target*."""
    fork_idx = _resolve_fork_point(target, branch)
    cursor = _find_merge_cursor(target, branch.session_id)
    if cursor is None or force:
        return fork_idx, fork_idx, False, cursor

    branch_items = branch.transcript.items
    if cursor.last_merged_item_id:
        for i in range(len(branch_items) - 1, -1, -1):
            if _item_anchor_token(branch_items[i]) == cursor.last_merged_item_id:
                slice_start = max(fork_idx, i + 1)
                return fork_idx, slice_start, True, cursor

    # Cursor anchor disappeared (e.g. branch was rewound before last merged turn): slice from fork_idx.
    return fork_idx, fork_idx, False, cursor


def _default_branch_summary(branch: Session, divergence: Sequence[TranscriptItem]) -> str:
    # Prefer the final assistant answer (no pending tool calls) over mid-turn tool-progress blurbs.
    for item in reversed(divergence):
        if isinstance(item, AssistantItem) and not item.tool_calls and item.content.strip():
            text = item.content.strip()
            return text if len(text) <= 1500 else text[:1497] + "..."
    for item in reversed(divergence):
        if isinstance(item, AssistantItem) and item.content.strip():
            text = item.content.strip()
            return text if len(text) <= 1500 else text[:1497] + "..."
    user_previews = [
        it.content.strip().splitlines()[0][:120]
        for it in divergence
        if isinstance(it, UserItem) and it.content.strip()
    ]
    if user_previews:
        return "Explored: " + "; ".join(user_previews[:3])
    return f"Merged {len(divergence)} item(s) from {branch.session_id}"


def _select_cherry_pick_items(
    divergence: Sequence[TranscriptItem],
    items_spec: str,
) -> list[TranscriptItem]:
    """Select 0-based indices within *divergence* and close tool-call/result pairs automatically."""
    normalized_spec = items_spec.replace("..", ":")
    base_indices = parse_index_spec(normalized_spec, len(divergence))
    chosen: set[int] = set(base_indices)

    call_owner: dict[str, int] = {}
    assistant_calls: dict[int, set[str]] = {}
    call_results: dict[str, list[int]] = collections.defaultdict(list)
    for idx, it in enumerate(divergence):
        if isinstance(it, AssistantItem) and it.tool_calls:
            cids = {tc.id for tc in it.tool_calls if tc.id}
            if cids:
                assistant_calls[idx] = cids
                for cid in cids:
                    call_owner.setdefault(cid, idx)
        elif isinstance(it, ToolResultItem) and it.call_id:
            call_results[it.call_id].append(idx)

    changed = True
    while changed:
        changed = False
        for idx in list(chosen):
            if idx in assistant_calls:
                for cid in assistant_calls[idx]:
                    for res_idx in call_results.get(cid, ()):
                        if res_idx not in chosen:
                            chosen.add(res_idx)
                            changed = True
            it = divergence[idx]
            if isinstance(it, ToolResultItem) and it.call_id and it.call_id in call_owner:
                owner_idx = call_owner[it.call_id]
                if owner_idx not in chosen:
                    chosen.add(owner_idx)
                    changed = True

    return [divergence[i] for i in sorted(chosen)]


def _validate_and_prepare_replay(
    target_items: Sequence[TranscriptItem],
    divergence: Sequence[TranscriptItem],
) -> tuple[list[TranscriptItem], int]:
    """Validate strict chronological 1:1 tool pairing in *divergence* and remap any ID collisions with *target*."""
    open_calls: collections.Counter[str] = collections.Counter()
    for idx, it in enumerate(divergence):
        if isinstance(it, AssistantItem):
            for tc in it.tool_calls:
                if tc.id:
                    open_calls[tc.id] += 1
        elif isinstance(it, ToolResultItem):
            cid = it.call_id
            if not cid:
                raise ValueError(f"replay merge failed: divergence item[{idx}] has tool result with empty call_id")
            if open_calls[cid] <= 0:
                raise ValueError(
                    f"replay merge failed: divergence item[{idx}] has unmatched or duplicate tool result for call_id {cid!r}"
                )
            open_calls[cid] -= 1

    unanswered = sorted(cid for cid, cnt in open_calls.items() if cnt > 0)
    if unanswered:
        raise ValueError(
            f"replay merge failed: branch has unanswered tool_call(s) {unanswered} in divergence slice"
        )

    existing_item_ids: set[str] = set()
    existing_call_ids: set[str] = set()
    for it in target_items:
        match it:
            case UserItem(id=iid) | HarnessNote(id=iid):
                if iid:
                    existing_item_ids.add(iid)
            case AssistantItem(id=iid, tool_calls=calls):
                if iid:
                    existing_item_ids.add(iid)
                for tc in calls:
                    if tc.id:
                        existing_call_ids.add(tc.id)
            case ToolResultItem(id=iid, call_id=cid):
                if iid:
                    existing_item_ids.add(iid)
                if cid:
                    existing_call_ids.add(cid)
            case CustomItem():
                pass
            case _ as unreachable:
                assert_never(unreachable)

    def _fresh_id(prefix: str, used: set[str]) -> str:
        while True:
            cand = f"{prefix}_m{uuid.uuid4().hex[:4]}"
            if cand not in used:
                used.add(cand)
                return cand

    remapped_count = 0
    active_call_remap: dict[str, collections.deque[str]] = collections.defaultdict(collections.deque)
    prepared: list[TranscriptItem] = []

    for it in divergence:
        match it:
            case UserItem(id=iid):
                if iid and iid in existing_item_ids:
                    new_iid = _fresh_id(iid, existing_item_ids)
                    remapped_count += 1
                    prepared.append(replace(it, id=new_iid))
                else:
                    if iid:
                        existing_item_ids.add(iid)
                    prepared.append(it)
            case HarnessNote(id=iid):
                if iid and iid in existing_item_ids:
                    new_iid = _fresh_id(iid, existing_item_ids)
                    remapped_count += 1
                    prepared.append(replace(it, id=new_iid))
                else:
                    if iid:
                        existing_item_ids.add(iid)
                    prepared.append(it)
            case AssistantItem(id=iid, tool_calls=calls):
                new_iid = iid
                if iid and iid in existing_item_ids:
                    new_iid = _fresh_id(iid, existing_item_ids)
                    remapped_count += 1
                elif iid:
                    existing_item_ids.add(iid)

                new_calls: list[ToolCall] = []
                calls_changed = False
                for tc in calls:
                    if tc.id and tc.id in existing_call_ids:
                        new_cid = _fresh_id(tc.id, existing_call_ids)
                        active_call_remap[tc.id].append(new_cid)
                        new_calls.append(replace(tc, id=new_cid))
                        remapped_count += 1
                        calls_changed = True
                    else:
                        if tc.id:
                            existing_call_ids.add(tc.id)
                            active_call_remap[tc.id].append(tc.id)
                        new_calls.append(tc)

                if new_iid != iid or calls_changed:
                    prepared.append(replace(it, id=new_iid, tool_calls=tuple(new_calls)))
                else:
                    prepared.append(it)
            case ToolResultItem(id=iid, call_id=cid):
                new_iid = iid
                if iid and iid in existing_item_ids:
                    new_iid = _fresh_id(iid, existing_item_ids)
                    remapped_count += 1
                elif iid:
                    existing_item_ids.add(iid)

                new_cid = cid
                if cid and active_call_remap.get(cid):
                    new_cid = active_call_remap[cid].popleft()
                elif cid:
                    existing_call_ids.add(cid)

                if new_iid != iid or new_cid != cid:
                    prepared.append(replace(it, id=new_iid, call_id=new_cid))
                else:
                    prepared.append(it)
            case CustomItem():
                prepared.append(it)
            case _ as unreachable:
                assert_never(unreachable)

    return prepared, remapped_count


def _compact_tool_outputs_for_pruned_merge(
    items: Sequence[TranscriptItem],
    *,
    branch_session_id: str,
    prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS,
) -> tuple[list[TranscriptItem], int]:
    """Keep all reasoning & tool calls verbatim while stubbing bulky `ToolResultItem` outputs."""
    out_items: list[TranscriptItem] = []
    pruned_count = 0
    for it in items:
        if isinstance(it, ToolResultItem) and (len(it.output) > prune_min_chars or bool(it.attachments)):
            head = it.output[:_PRUNED_HEAD_CHARS].rstrip()
            if len(it.output) > _PRUNED_HEAD_CHARS:
                head += "…"
            where = (
                f"full output: {it.output_path} / `mem session {branch_session_id}`"
                if it.output_path
                else f"full trace: `mem session {branch_session_id}`"
            )
            att_note = f", {len(it.attachments)} attachment(s) omitted" if it.attachments else ""
            stub = (
                f"[pruned during merge from {branch_session_id}: {len(it.output):,} chars, exit={it.exit_code}{att_note}; {where}]"
                + (f"\n{head}" if head else "")
            )
            out_items.append(replace(it, output=stub, attachments=()))
            pruned_count += 1
        else:
            out_items.append(it)
    return out_items, pruned_count


def _inspect_branch_git_diff(branch: Session) -> GitBranchDiff | None:
    if not (branch.meta.worktree_path or branch.meta.git_branch):
        return None
    return inspect_git_branch(
        branch.meta.worktree_path,
        base_commit=branch.meta.git_base_commit,
        git_branch=branch.meta.git_branch,
        repo_root=branch.meta.worktree_repo_root,
    )


def _format_git_diff_oneliner(gdiff: GitBranchDiff | None, *, branch_id: str) -> str:
    if gdiff is None or gdiff.error or not gdiff.has_changes:
        return ""
    bits: list[str] = []
    if gdiff.commits_ahead:
        bits.append(f"+{gdiff.commits_ahead} commit(s)")
    if gdiff.dirty_files:
        bits.append(f"{gdiff.dirty_files} uncommitted")
    if gdiff.files_changed:
        bits.append(f"{len(gdiff.files_changed)} file(s), +{gdiff.insertions}/-{gdiff.deletions}")
    detail = ", ".join(bits)
    br = gdiff.git_branch or gdiff.worktree_path
    return f"Git worktree: branch {br} ({detail}; inspect via `btr diff {branch_id} --patch`)."


def _build_merge_payload(
    target: Session,
    branch: Session,
    divergence: Sequence[TranscriptItem],
    *,
    mode: MergeMode,
    summary: str | None = None,
    strip_meters: bool = True,
    prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS,
    git_note: str = "",
) -> tuple[list[TranscriptItem], str, int, int, int, int]:
    """Construct `(items_to_append, summary_text, merged_count, pruned_tools, stripped_meters, remapped_ids)`."""
    branch_label = f"{branch.session_id} ({branch.meta.title})" if branch.meta.title else branch.session_id

    if mode == "squash":
        summary_text = (summary or "").strip() or _default_branch_summary(branch, divergence)
        git_line = f"{git_note}\n" if git_note else ""
        note_content = (
            f"[merged branch {branch_label} — {len(divergence)} item(s) squashed]:\n"
            f"{summary_text}\n"
            f"{git_line}"
            f"(Full raw branch trace archived in memory.db; inspect via `mem session {branch.session_id}`.)"
        )
        note = HarnessNote(id=f"h_{uuid.uuid4().hex[:8]}", content=note_content)
        return [note], summary_text, len(divergence), 0, 0, 0

    filtered: list[TranscriptItem] = []
    stripped_meters = 0
    for it in divergence:
        if strip_meters and _is_meter_note(it):
            stripped_meters += 1
            continue
        filtered.append(it)

    if not filtered:
        raise ValueError(f"branch {branch.session_id!r} has only harness meter notes after fork point")

    prepared, remapped_ids = _validate_and_prepare_replay(target.transcript.items, filtered)

    if mode == "pruned":
        compacted, pruned_tools = _compact_tool_outputs_for_pruned_merge(
            prepared,
            branch_session_id=branch.session_id,
            prune_min_chars=prune_min_chars,
        )
        summary_text = (summary or "").strip() or (
            f"Pruned-replayed {len(compacted)} item(s) from {branch_label} "
            f"({pruned_tools} bulky tool output(s) compacted)"
        )
        header_note = HarnessNote(
            id=f"h_{uuid.uuid4().hex[:8]}",
            content=(
                f"[merged branch {branch_label} via pruned-replay — {len(compacted)} item(s), "
                f"{pruned_tools} bulky tool output(s) compacted; inspect raw via `mem session {branch.session_id}`]"
            ),
        )
        return [header_note, *compacted], summary_text, len(compacted), pruned_tools, stripped_meters, remapped_ids

    summary_text = (summary or "").strip() or f"Replayed {len(prepared)} item(s) from {branch_label}"
    header_note = HarnessNote(
        id=f"h_{uuid.uuid4().hex[:8]}",
        content=f"[merged branch {branch_label} via replay — {len(prepared)} item(s)]",
    )
    return [header_note, *prepared], summary_text, len(prepared), 0, stripped_meters, remapped_ids


def diff_branch(
    target: Session,
    branch: Session,
    *,
    force: bool = False,
    strip_meters: bool = True,
    prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS,
) -> BranchDiff:
    """Inspect a branch's divergence and token footprint across `squash`/`pruned`/`replay` without mutating state."""
    if target.session_id == branch.session_id:
        raise ValueError("cannot diff a session against itself")

    fork_idx, slice_start, _incremental, cursor = _resolve_merge_slice(target, branch, force=force)
    all_divergence = list(branch.transcript.items[fork_idx:])
    pending = list(branch.transcript.items[slice_start:])

    user_turns = sum(1 for it in pending if isinstance(it, UserItem))
    assistant_turns = sum(1 for it in pending if isinstance(it, AssistantItem))
    tool_calls = sum(len(it.tool_calls) for it in pending if isinstance(it, AssistantItem))
    tool_results = sum(1 for it in pending if isinstance(it, ToolResultItem))

    default_summary = _default_branch_summary(branch, pending) if pending else ""
    est_squash = 0
    est_pruned = 0
    est_replay = 0
    replay_valid = True
    replay_error = ""

    if pending:
        sq_items, *_ = _build_merge_payload(target, branch, pending, mode="squash", strip_meters=strip_meters)
        est_squash = _estimate_items_tokens(sq_items)
        try:
            pr_items, *_ = _build_merge_payload(
                target,
                branch,
                pending,
                mode="pruned",
                strip_meters=strip_meters,
                prune_min_chars=prune_min_chars,
            )
            rp_items, *_ = _build_merge_payload(
                target,
                branch,
                pending,
                mode="replay",
                strip_meters=strip_meters,
            )
            est_pruned = _estimate_items_tokens(pr_items)
            est_replay = _estimate_items_tokens(rp_items)
        except ValueError as exc:
            replay_valid = False
            replay_error = str(exc)

    git_diff = _inspect_branch_git_diff(branch)
    previews = tuple((idx, it.role, _short_item_preview(it)) for idx, it in enumerate(pending))
    return BranchDiff(
        branch_session_id=branch.session_id,
        branch_title=branch.meta.title,
        parent_id=branch.meta.parent_id,
        fork_item_index=fork_idx,
        slice_start_index=slice_start,
        total_branch_items=len(branch.transcript.items),
        divergence_items=len(all_divergence),
        pending_items=len(pending),
        already_merged=(cursor is not None),
        last_merged_mode=cursor.mode if cursor is not None else "",
        last_merged_at=cursor.merged_at if cursor is not None else "",
        user_turns=user_turns,
        assistant_turns=assistant_turns,
        tool_calls=tool_calls,
        tool_results=tool_results,
        est_tokens_squash=est_squash,
        est_tokens_pruned=est_pruned,
        est_tokens_replay=est_replay,
        replay_valid=replay_valid,
        replay_error=replay_error,
        preview_items=previews,
        default_summary=default_summary,
        git_diff=git_diff,
    )


def merge(
    target: Session,
    branch: Session,
    *,
    mode: MergeMode = "squash",
    summary: str | None = None,
    items_spec: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    strip_meters: bool = True,
    prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS,
    git_action: GitIntegrateAction = "none",
    cleanup_worktree: bool = False,
    force_cleanup: bool = False,
    delete_branch: bool = False,
) -> MergeResult:
    """Fold *branch*'s post-fork divergence into *target* (`squash`, `pruned`, or `replay`, append-only)."""
    if mode not in ("squash", "pruned", "replay"):
        raise ValueError(f"merge mode must be 'squash', 'pruned', or 'replay', got {mode!r}")
    if git_action not in ("none", "apply", "merge"):
        raise ValueError(f"git_action must be 'none', 'apply', or 'merge', got {git_action!r}")
    if target.session_id == branch.session_id:
        raise ValueError("cannot merge a session into itself")
    if git_action != "none" and not (branch.meta.worktree_path or branch.meta.git_branch):
        raise ValueError(f"branch {branch.session_id!r} has no associated git worktree/branch for git_action={git_action!r}")

    fork_idx, slice_start, is_incremental, prior_cursor = _resolve_merge_slice(target, branch, force=force)
    raw_divergence = list(branch.transcript.items[slice_start:])
    if not raw_divergence:
        if prior_cursor is not None and not force:
            raise ValueError(
                f"branch {branch.session_id!r} is already up to date "
                f"(merged up to item {prior_cursor.last_merged_index}; pass --force to re-merge)"
            )
        raise ValueError(f"branch {branch.session_id!r} has no new turns after fork point to merge")

    selected_divergence = (
        _select_cherry_pick_items(raw_divergence, items_spec) if items_spec is not None else raw_divergence
    )
    if not selected_divergence:
        raise ValueError(f"items selection {items_spec!r} matched no divergence items in {branch.session_id!r}")

    git_diff = _inspect_branch_git_diff(branch)
    git_note = _format_git_diff_oneliner(git_diff, branch_id=branch.session_id)

    items_to_append, summary_text, merged_count, pruned_tools, stripped_meters, remapped_ids = _build_merge_payload(
        target,
        branch,
        selected_divergence,
        mode=mode,
        summary=summary,
        strip_meters=strip_meters,
        prune_min_chars=prune_min_chars,
        git_note=git_note,
    )
    est_tokens = _estimate_items_tokens(items_to_append)

    # Validate/execute git integration BEFORE mutating target transcript so conflicts fail cleanly.
    git_res: GitIntegrateResult | None = None
    if git_action == "apply":
        git_res = apply_worktree_patch(
            target.workdir,
            worktree_path=branch.meta.worktree_path,
            base_commit=branch.meta.git_base_commit,
            git_branch=branch.meta.git_branch,
            repo_root=branch.meta.worktree_repo_root,
            dry_run=dry_run,
        )
    elif git_action == "merge":
        git_res = merge_worktree_branch(
            target.workdir,
            worktree_path=branch.meta.worktree_path,
            base_commit=branch.meta.git_base_commit,
            git_branch=branch.meta.git_branch,
            repo_root=branch.meta.worktree_repo_root,
            dry_run=dry_run,
        )

    cleanup_res: WorktreeCleanupResult | None = None
    if not dry_run:
        target.append_transcript(
            items_to_append,
            reason=f"Merged branch {branch.session_id} ({mode}, {merged_count} item(s)): {summary_text[:200]}",
            event_type=EventType.SESSION_MERGE,
            payload={
                "target_session_id": target.session_id,
                "branch_session_id": branch.session_id,
                "mode": mode,
                "fork_item_index": fork_idx,
                "slice_start_index": slice_start,
                "incremental": is_incremental,
                "merged_items": merged_count,
                "pruned_tool_outputs": pruned_tools,
                "stripped_meters": stripped_meters,
                "remapped_ids": remapped_ids,
                "items_spec": items_spec or "",
                "est_tokens_added": est_tokens,
                "summary": summary_text,
                **(
                    {
                        "git_action": git_res.action,
                        "git_branch": git_res.git_branch,
                        "git_summary": git_res.summary,
                    }
                    if git_res is not None
                    else {}
                ),
            },
        )
        # Advance cursor only when merging the full pending slice (cherry-pick leaves unselected items available).
        if items_spec is None:
            prev_total = prior_cursor.merged_items if (prior_cursor is not None and is_incremental) else 0
            new_cursor = MergeCursor(
                branch_session_id=branch.session_id,
                mode=mode,
                last_merged_item_id=_item_anchor_token(raw_divergence[-1]),
                last_merged_index=len(branch.transcript.items),
                merged_items=prev_total + merged_count,
                merged_at=utc_now_iso(),
            )
            _upsert_merge_cursor(target, new_cursor)
        if cleanup_worktree and branch.meta.worktree_path:
            cleanup_res = remove_git_worktree(
                branch.meta.worktree_path,
                repo_root=branch.meta.worktree_repo_root,
                git_branch=branch.meta.git_branch,
                force=force_cleanup,
                delete_branch=delete_branch,
                home=target.home,
            )

    return MergeResult(
        branch_session_id=branch.session_id,
        mode=mode,
        fork_item_index=fork_idx,
        slice_start_index=slice_start,
        incremental=is_incremental,
        dry_run=dry_run,
        merged_items=merged_count,
        pruned_tool_outputs=pruned_tools,
        stripped_meters=stripped_meters,
        remapped_ids=remapped_ids,
        est_tokens_added=est_tokens,
        summary=summary_text,
        git_result=git_res,
        worktree_cleanup=cleanup_res,
    )


def merge_many(
    target: Session,
    branches: Sequence[Session],
    *,
    mode: MergeMode = "squash",
    summary: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    strip_meters: bool = True,
    prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS,
) -> MultiMergeResult:
    """Fan-in merge across multiple branches, skipping up-to-date/empty branches cleanly."""
    if not branches:
        raise ValueError("merge_many requires at least one branch")
    if mode not in ("squash", "pruned", "replay"):
        raise ValueError(f"merge mode must be 'squash', 'pruned', or 'replay', got {mode!r}")

    seen_ids: set[str] = set()
    unique_branches: list[Session] = []
    for br in branches:
        if br.session_id == target.session_id:
            raise ValueError("cannot merge a session into itself")
        if br.session_id not in seen_ids:
            seen_ids.add(br.session_id)
            unique_branches.append(br)

    # In squash mode across >=2 branches, fold into one clean comparative synthesis note (plus cursors & events).
    if mode == "squash" and len(unique_branches) > 1:
        merged_results: list[MergeResult] = []
        skipped: list[tuple[str, str]] = []
        sections: list[str] = []
        pending_cursors: list[MergeCursor] = []

        for br in unique_branches:
            fork_idx, slice_start, is_incremental, prior_cursor = _resolve_merge_slice(target, br, force=force)
            raw_div = list(br.transcript.items[slice_start:])
            if not raw_div:
                reason = "already up to date" if prior_cursor is not None else "no new turns after fork point"
                skipped.append((br.session_id, reason))
                continue
            summary_text = _default_branch_summary(br, raw_div)
            label = f"{br.session_id} ({br.meta.title})" if br.meta.title else br.session_id
            br_git_line = _format_git_diff_oneliner(_inspect_branch_git_diff(br), branch_id=br.session_id)
            git_suffix = f"{br_git_line}\n" if br_git_line else ""
            sections.append(
                f"### Branch {label} ({len(raw_div)} item(s))\n"
                f"{summary_text}\n"
                f"{git_suffix}"
                f"(inspect raw: `mem session {br.session_id}`)"
            )
            merged_results.append(
                MergeResult(
                    branch_session_id=br.session_id,
                    mode="squash",
                    fork_item_index=fork_idx,
                    slice_start_index=slice_start,
                    incremental=is_incremental,
                    dry_run=dry_run,
                    merged_items=len(raw_div),
                    summary=summary_text,
                )
            )
            prev_total = prior_cursor.merged_items if (prior_cursor is not None and is_incremental) else 0
            pending_cursors.append(
                MergeCursor(
                    branch_session_id=br.session_id,
                    mode="squash",
                    last_merged_item_id=_item_anchor_token(raw_div[-1]),
                    last_merged_index=len(br.transcript.items),
                    merged_items=prev_total + len(raw_div),
                    merged_at=utc_now_iso(),
                )
            )

        if not merged_results:
            reasons = "; ".join(f"{bid}: {rsn}" for bid, rsn in skipped)
            raise ValueError(f"no branches had new turns to merge ({reasons})")

        header_line = f"[merged {len(merged_results)} branch(es) via fan-in squash]"
        if summary and summary.strip():
            header_line += f": {summary.strip()}"
        else:
            header_line += ":"
        synth_note = HarnessNote(
            id=f"h_{uuid.uuid4().hex[:8]}",
            content=f"{header_line}\n\n" + "\n\n".join(sections),
        )
        est_tokens = _estimate_items_tokens([synth_note])
        if not dry_run:
            target.append_transcript(
                [synth_note],
                reason=f"Fan-in merged {len(merged_results)} branch(es): {', '.join(r.branch_session_id for r in merged_results)}",
                event_type=EventType.SESSION_MERGE,
                payload={
                    "target_session_id": target.session_id,
                    "branch_session_ids": [r.branch_session_id for r in merged_results],
                    "mode": "squash",
                    "fan_in": True,
                    "merged_items": sum(r.merged_items for r in merged_results),
                    "est_tokens_added": est_tokens,
                },
            )
            for cur in pending_cursors:
                _upsert_merge_cursor(target, cur)

        return MultiMergeResult(
            merged=tuple(merged_results),
            skipped=tuple(skipped),
            mode="squash",
            dry_run=dry_run,
            est_tokens_added=est_tokens,
        )

    # Single branch or replay/pruned mode: fold sequentially with per-branch validation & cursors.
    merged_results_seq: list[MergeResult] = []
    skipped_seq: list[tuple[str, str]] = []
    total_tokens = 0
    for br in unique_branches:
        fork_idx, slice_start, _inc, prior_cursor = _resolve_merge_slice(target, br, force=force)
        if not br.transcript.items[slice_start:]:
            reason = "already up to date" if prior_cursor is not None else "no new turns after fork point"
            skipped_seq.append((br.session_id, reason))
            continue
        res = merge(
            target,
            br,
            mode=mode,
            force=force,
            dry_run=dry_run,
            strip_meters=strip_meters,
            prune_min_chars=prune_min_chars,
        )
        merged_results_seq.append(res)
        total_tokens += res.est_tokens_added

    if not merged_results_seq:
        reasons = "; ".join(f"{bid}: {rsn}" for bid, rsn in skipped_seq)
        raise ValueError(f"no branches had new turns to merge ({reasons})")

    return MultiMergeResult(
        merged=tuple(merged_results_seq),
        skipped=tuple(skipped_seq),
        mode=mode,
        dry_run=dry_run,
        est_tokens_added=total_tokens,
    )


def _yaml_scalar(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def resolve_export_path(session: Session, explicit_path: str | None = None) -> Path:
    """Resolve the destination `.md` file path for `/export [path.md]`."""
    if explicit_path and explicit_path.strip():
        raw = Path(explicit_path.strip()).expanduser()
        return raw.resolve() if raw.is_absolute() else (session.workdir / raw).resolve()
    if session.config.export_dir:
        return (Path(session.config.export_dir).expanduser().resolve() / f"{session.session_id}.md")
    return (session.workdir / f"{session.session_id}.md").resolve()


def export_markdown(session: Session, *, include_tools: bool = False) -> str:
    """Export *session* to clean Obsidian-ready Markdown with YAML frontmatter.

    By default exports user/assistant prose only (skipping noisy tool outputs and `[btr]` meter notes);
    pass `include_tools=True` (`--full`) to include shell commands, tool results, and harness notes.
    """
    m = session.meta
    date_str = (
        _dt.datetime.fromtimestamp(m.t0, _dt.UTC).strftime("%Y-%m-%d")
        if m.t0 > 0
        else _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d")
    )
    title = m.title or session.session_id
    model = m.model or session.config.model or ""
    lines: list[str] = [
        "---",
        f"session_id: {_yaml_scalar(session.session_id)}",
        f"title: {_yaml_scalar(title)}",
        f"model: {_yaml_scalar(model)}",
        f"date: {date_str}",
        f"workdir: {_yaml_scalar(str(session.workdir))}",
    ]
    if m.parent_id:
        lines.append(f"parent_id: {_yaml_scalar(m.parent_id)}")
    lines.extend(["---", "", f"# {title}", ""])

    blocks: list[str] = []
    for item in session.transcript.items:
        match item:
            case UserItem(content=content):
                text = content.strip()
                if text:
                    blocks.append(f"## User\n\n{text}")
            case AssistantItem(content=content, tool_calls=calls):
                parts: list[str] = []
                text = content.strip()
                if text:
                    parts.append(text)
                if include_tools and calls:
                    call_lines = [
                        f"- `{tc.description}`: `{tc.command}`" if tc.description else f"- `{tc.command}`"
                        for tc in calls
                    ]
                    parts.append("**Tool Calls**\n" + "\n".join(call_lines))
                if parts:
                    blocks.append("## Assistant\n\n" + "\n\n".join(parts))
            case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out):
                if not include_tools:
                    continue
                head = f"### Tool Result (`{cid}`, exit `{rc}`)" + (f" — `{cmd}`" if cmd else "")
                body = out.rstrip("\n")
                blocks.append(f"{head}\n\n```text\n{body}\n```")
            case HarnessNote(content=content):
                if not include_tools:
                    continue
                text = content.strip()
                if text:
                    blocks.append(f"> {text}")
            case CustomItem(role=role, data=data):
                content_val = data.get("content")
                body = content_val.strip() if isinstance(content_val, str) else json.dumps(dict(data), ensure_ascii=False)
                if body:
                    blocks.append(f"## {role.title()}\n\n{body}")
            case _ as unreachable:
                assert_never(unreachable)

    if blocks:
        lines.append("\n\n".join(blocks))
    else:
        lines.append("*(No conversation turns yet.)*")
    return "\n".join(lines).rstrip() + "\n"
