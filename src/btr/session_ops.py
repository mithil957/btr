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
from .transcript import validate_tool_call_protocol
from .types import (
    AssistantItem,
    CustomItem,
    EventType,
    ForkBoundary,
    HarnessNote,
    MergeCursor,
    ToolResultItem,
    TranscriptItem,
    UserItem,
)
from .worktree import (
    GitBranchDiff,
    GitIntegrateAction,
    GitIntegrateResult,
    WorktreeCleanupResult,
    WorktreeError,
    WorktreeInfo,
    apply_worktree_patch,
    create_git_worktree,
    detect_git_repo,
    inspect_git_branch,
    merge_worktree_branch,
    remove_git_worktree,
)

__all__ = [
    "BranchDiff", "MergeMode", "MergeResult", "MultiMergeResult", "RewindResult",
    "diff_branch", "export_markdown", "fork", "merge", "merge_many", "rename",
    "resolve_export_path", "rewind", "set_model",
]

type MergeMode = Literal["squash", "pruned", "replay"]
_METER_NOTE_RE = re.compile(r"^\[btr\]\s+turn\s+\d+\s+\|\s+context\b")
_DEFAULT_PRUNE_MIN_CHARS = 500
_PRUNED_HEAD_CHARS = 240


@dataclass(slots=True, frozen=True, kw_only=True)
class MergeResult:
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
    merged: tuple[MergeResult, ...]
    skipped: tuple[tuple[str, str], ...]
    mode: MergeMode
    dry_run: bool = False
    est_tokens_added: int = 0


@dataclass(slots=True, frozen=True, kw_only=True)
class RewindResult:
    turn_number: int
    item_index: int
    removed_items: int
    remaining_items: int
    rewound_prompt: str


def _item_anchor_token(item: TranscriptItem) -> str:
    match item:
        case UserItem(id=iid):
            return f"user:{iid}"
        case AssistantItem(id=iid):
            return f"assistant:{iid}"
        case ToolResultItem(id=iid):
            return f"tool:{iid}"
        case HarnessNote(id=iid):
            return f"harness:{iid}"
        case CustomItem(role=role, data=data) as ci:
            if ci.id:
                return f"custom:{role}:id:{ci.id}"
            return f"custom:{role}:{hashlib.sha256(json.dumps(dict(data), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]}"
        case _ as unreachable:
            assert_never(unreachable)


def _estimate_items_tokens(items: Sequence[TranscriptItem]) -> int:
    total = sum(len(json.dumps(it.to_dict(), ensure_ascii=False, separators=(",", ":"))) for it in items)
    return max(1, total // 4) if total > 0 else 0


def _is_meter_note(item: TranscriptItem) -> bool:
    return isinstance(item, HarnessNote) and bool(_METER_NOTE_RE.match(item.content.strip()))


def _short_item_preview(item: TranscriptItem, limit: int = 90) -> str:
    match item:
        case UserItem(content=raw) | HarnessNote(content=raw):
            pass
        case AssistantItem(content=content, tool_calls=calls):
            parts = [*([content.strip()] if content.strip() else [])]
            if calls:
                descs = ", ".join(tc.description or tc.command for tc in calls[:2])
                parts.append(f"[{len(calls)} tool: {descs}{f' (+{len(calls) - 2})' if len(calls) > 2 else ''}]")
            raw = " ".join(parts)
        case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out):
            first = out.strip().splitlines()[0] if out.strip() else ""
            head = f"call={cid} exit={rc}" + (f" $ {cmd}" if cmd else "")
            raw = f"{head} | {first}" if first else head
        case CustomItem(role=role, data=data):
            raw = data["content"] if isinstance(data.get("content"), str) else f"[{role}] {json.dumps(dict(data), ensure_ascii=False)}"
        case _ as unreachable:
            assert_never(unreachable)
    flat = re.sub(r"\s+", " ", raw).strip()
    return flat if len(flat) <= limit else flat[: max(1, limit - 1)] + "…"


def rename(session: Session, title: str) -> str:
    if not (clean := title.strip()):
        raise ValueError("session title cannot be empty")
    session.update_meta(title=clean)
    session.sync_memory_session()
    session.record_event(EventType.HARNESS_NOTE, role="harness", content=f"Renamed session to: {clean}", payload={"title": clean})
    return clean


def set_model(session: Session, model: str | None) -> str | None:
    stripped = (model or "").strip()
    clean = None if (model is None or not stripped or stripped.lower() in ("default", "none")) else stripped
    session.update_config(model=clean)
    session.update_meta(model=clean or "")
    session.sync_memory_session()
    return clean


def rewind(session: Session, turn_number_1based: int) -> RewindResult:
    turns = session.transcript.user_turn_indices()
    if not turns:
        raise ValueError("no user turns in transcript to rewind")
    if not (1 <= turn_number_1based <= len(turns)):
        raise ValueError(f"turn number must be between 1 and {len(turns)}")
    item_idx, _ = turns[turn_number_1based - 1]
    target = session.transcript.items[item_idx]
    rewound_prompt = target.content if isinstance(target, (UserItem, AssistantItem, HarnessNote)) else ""
    before_len = len(session.transcript.items)
    remaining = list(session.transcript.items[:item_idx])
    removed = before_len - len(remaining)

    updates: dict[str, object] = {}
    if session.meta.fork_item_index is not None and item_idx < session.meta.fork_item_index:
        updates.update(fork_item_index=item_idx, fork_anchor_ids=tuple(_item_anchor_token(it) for it in remaining))
    if session.meta.fork_boundaries:
        kept = tuple(b for b in session.meta.fork_boundaries if b.item_index <= item_idx)
        if kept != session.meta.fork_boundaries:
            updates["fork_boundaries"] = kept
        if not kept:
            updates.update(cache_origin_session_id="", cache_origin_workdir="", cache_origin_shell="")
    if item_idx == 0 and (session.meta.cache_origin_session_id or session.meta.cache_origin_workdir or session.meta.cache_origin_shell):
        updates.update(cache_origin_session_id="", cache_origin_workdir="", cache_origin_shell="", fork_boundaries=())
    if updates:
        session.update_meta(**updates)

    session.replace_transcript(
        remaining, reason=f"Rewound conversation before prompt #{turn_number_1based}: {rewound_prompt[:200]}",
        event_type=EventType.REWIND,
        payload={"turn_number": turn_number_1based, "item_index": item_idx, "removed_items": removed, "remaining_items": len(remaining), "rewound_prompt": rewound_prompt},
    )
    return RewindResult(turn_number=turn_number_1based, item_index=item_idx, removed_items=removed, remaining_items=len(remaining), rewound_prompt=rewound_prompt)


def fork(
    store: SessionStore, session: Session, title: str | None = None, *,
    preserve_cache: bool = True, workdir: Path | str | None = None, shell_name: str | None = None,
    worktree: bool = False, worktree_branch: str | None = None, worktree_path: Path | str | None = None,
    copy_dirty: bool = False, precreated_worktree: WorktreeInfo | None = None,
) -> Session:
    if (worktree or precreated_worktree is not None) and workdir is not None:
        raise ValueError("cannot specify both explicit workdir and worktree=True")
    if (worktree_branch or worktree_path or copy_dirty) and not (worktree or precreated_worktree is not None):
        raise ValueError("worktree_branch/worktree_path/copy_dirty require worktree=True")
    fork_title = (title or "").strip() or f"{session.meta.title or session.session_id} (fork)"
    wt_info = precreated_worktree or (
        create_git_worktree(session.workdir, home=store.home, label=fork_title, branch_name=worktree_branch, worktree_path=Path(worktree_path) if worktree_path is not None else None, copy_dirty=copy_dirty)
        if worktree else None
    )
    forked: Session | None = None
    try:
        fork_cfg = session.config
        if wt_info is not None:
            fork_cfg = fork_cfg.with_overrides(workdir=str(wt_info.child_workdir))
        elif workdir is not None:
            fork_cfg = fork_cfg.with_overrides(workdir=str(Path(workdir).expanduser().resolve()))
        eff_shell = shell_name if shell_name is not None else session.meta.shell
        forked = store.create(fork_cfg, initial_items=session.transcript.items, parent_id=session.session_id, title=fork_title, provider=session.meta.provider, shell=eff_shell)
        if forked.transcript.repair_open_calls("[btr: forked child branch during in-flight parent tool call]"):
            forked.transcript.save(mark_good=True)

        fork_idx = len(forked.transcript.items)
        fork_anchors = tuple(_item_anchor_token(it) for it in forked.transcript.items)
        origin_sid = origin_wd = origin_shell = ""
        fork_bounds: tuple[ForkBoundary, ...] = ()
        if preserve_cache and fork_idx > 0:
            origin_sid = session.meta.cache_origin_session_id or session.session_id
            origin_wd = session.meta.cache_origin_workdir or str(session.workdir)
            origin_shell = session.meta.cache_origin_shell or session.meta.shell
            inherited = tuple(b for b in session.meta.fork_boundaries if b.item_index <= fork_idx)
            b_shell = eff_shell if (eff_shell and eff_shell != origin_shell) else ""
            fork_bounds = (*inherited, ForkBoundary(
                item_index=fork_idx, parent_id=session.session_id, session_id=forked.session_id, workdir=str(forked.workdir),
                shell=b_shell, git_branch=wt_info.git_branch if wt_info else "", worktree_path=str(wt_info.worktree_path) if wt_info else "",
                prefix_sha=forked.transcript.prefix_digest(fork_idx),
            ))
        m = session.meta
        forked.update_meta(
            model=m.model, fork_item_index=fork_idx, fork_anchor_ids=fork_anchors,
            cache_origin_session_id=origin_sid, cache_origin_workdir=origin_wd, cache_origin_shell=origin_shell, fork_boundaries=fork_bounds,
            worktree_path=str(wt_info.worktree_path) if wt_info else "", worktree_repo_root=str(wt_info.repo_root) if wt_info else "",
            git_branch=wt_info.git_branch if wt_info else "", git_base_commit=wt_info.base_commit if wt_info else "", git_base_tree=wt_info.base_tree if wt_info else "",
            turn=m.turn, model_calls=m.model_calls, tool_calls=m.tool_calls, transcript_edits=m.transcript_edits,
            last_context_tokens=m.last_context_tokens, input_tokens=m.input_tokens, cached_tokens=m.cached_tokens, output_tokens=m.output_tokens, thinking_tokens=m.thinking_tokens,
        )
        forked.sync_memory_session()
        forked.record_event(
            EventType.SESSION_FORK, role="harness", content=f"Forked from session {session.session_id} ({fork_idx} items)",
            payload={
                "parent_session_id": session.session_id, "parent_turn": m.turn, "fork_item_index": fork_idx,
                "fork_anchor_count": len(fork_anchors), "cache_origin_session_id": origin_sid, "items_copied": fork_idx,
                **({"worktree_path": str(wt_info.worktree_path), "worktree_repo_root": str(wt_info.repo_root), "git_branch": wt_info.git_branch, "git_base_commit": wt_info.base_commit, **({"git_base_tree": wt_info.base_tree} if wt_info.base_tree else {}), "copied_dirty": wt_info.copied_dirty} if wt_info else {}),
            },
        )
        return forked
    except BaseException:
        if forked is not None:
            forked.close()
        if wt_info is not None:
            with contextlib.suppress(Exception):
                remove_git_worktree(wt_info.worktree_path, repo_root=wt_info.repo_root, git_branch=wt_info.git_branch, force=True, delete_branch=True, home=store.home)
        raise


def _monotonic_anchor_match(items: Sequence[TranscriptItem], anchors: Sequence[str]) -> int:
    if not items or not anchors:
        return 0
    pos_map: dict[str, collections.deque[int]] = collections.defaultdict(collections.deque)
    for pos, tok in enumerate(anchors):
        pos_map[tok].append(pos)
    next_pos, last_match, total = 0, -1, len(anchors)
    for i, it in enumerate(items):
        if next_pos >= total:
            break
        if q := pos_map.get(_item_anchor_token(it)):
            while q and q[0] < next_pos:
                q.popleft()
            if q:
                next_pos, last_match = q.popleft() + 1, i
    return last_match + 1


def _resolve_fork_point(target: Session, branch: Session) -> int:
    b_items, t_items, anchors, recorded = branch.transcript.items, target.transcript.items, branch.meta.fork_anchor_ids, branch.meta.fork_item_index
    if branch.meta.parent_id == target.session_id and anchors:
        return _monotonic_anchor_match(b_items, anchors)
    if t_items and (shared_end := _monotonic_anchor_match(b_items, [_item_anchor_token(it) for it in t_items])) > 0:
        last = shared_end - 1
        if anchors:
            aset = set(anchors)
            shared_cids = {tc.id for it in b_items[: last + 1] if isinstance(it, AssistantItem) for tc in it.tool_calls if tc.id}
            while last + 1 < len(b_items) and isinstance(nxt := b_items[last + 1], ToolResultItem) and nxt.call_id in shared_cids and _item_anchor_token(nxt) in aset:
                last += 1
        return last + 1
    if anchors:
        return _monotonic_anchor_match(b_items, anchors)
    lcp = 0
    while lcp < min(len(t_items), len(b_items)) and _item_anchor_token(t_items[lcp]) == _item_anchor_token(b_items[lcp]):
        lcp += 1
    if branch.meta.parent_id == target.session_id and recorded is not None:
        clamped = min(recorded, len(b_items))
        if lcp == 0 or lcp >= clamped:
            return clamped
    return lcp


def _upsert_merge_cursor(target: Session, cursor: MergeCursor) -> None:
    target.update_meta(merged_branches=(*(c for c in target.meta.merged_branches if c.branch_session_id != cursor.branch_session_id), cursor))
    target.sync_memory_session()


def _resolve_merge_slice(target: Session, branch: Session, *, force: bool = False) -> tuple[int, int, bool, MergeCursor | None]:
    fork_idx = _resolve_fork_point(target, branch)
    cursor = next((c for c in target.meta.merged_branches if c.branch_session_id == branch.session_id), None)
    if cursor is None or force:
        return fork_idx, fork_idx, False, cursor
    if cursor.last_merged_item_id:
        for i in range(len(branch.transcript.items) - 1, -1, -1):
            if _item_anchor_token(branch.transcript.items[i]) == cursor.last_merged_item_id:
                return fork_idx, max(fork_idx, i + 1), True, cursor
    return fork_idx, fork_idx, False, cursor


def _default_branch_summary(branch: Session, divergence: Sequence[TranscriptItem]) -> str:
    for want_final in (True, False):
        for it in reversed(divergence):
            if isinstance(it, AssistantItem) and (not want_final or not it.tool_calls) and (t := it.content.strip()):
                return t if len(t) <= 1500 else t[:1497] + "..."
    if ups := [it.content.strip().splitlines()[0][:120] for it in divergence if isinstance(it, UserItem) and it.content.strip()]:
        return "Explored: " + "; ".join(ups[:3])
    return f"Merged {len(divergence)} item(s) from {branch.session_id}"


def _select_cherry_pick_items(divergence: Sequence[TranscriptItem], items_spec: str) -> list[TranscriptItem]:
    chosen = set(parse_index_spec(items_spec.replace("..", ":"), len(divergence)))
    open_calls: dict[str, collections.deque[int]] = collections.defaultdict(collections.deque)
    a_to_r: dict[int, list[int]] = collections.defaultdict(list)
    r_to_a: dict[int, int] = {}
    for idx, it in enumerate(divergence):
        if isinstance(it, AssistantItem):
            for tc in it.tool_calls:
                if tc.id:
                    open_calls[tc.id].append(idx)
        elif isinstance(it, ToolResultItem) and it.call_id and (q := open_calls.get(it.call_id)):
            owner = q.popleft()
            a_to_r[owner].append(idx)
            r_to_a[idx] = owner
    while True:
        added = {r for i in chosen for r in a_to_r.get(i, ())} | {r_to_a[i] for i in chosen if i in r_to_a}
        if added <= chosen:
            break
        chosen |= added
    return [divergence[i] for i in sorted(chosen)]


def _validate_and_prepare_replay(target_items: Sequence[TranscriptItem], divergence: Sequence[TranscriptItem]) -> tuple[list[TranscriptItem], int]:
    try:
        validate_tool_call_protocol(divergence)
    except ValueError as exc:
        raise ValueError(f"replay merge failed: {exc}") from exc
    used_ids = {it.id for it in target_items if isinstance(it, (UserItem, HarnessNote, AssistantItem, ToolResultItem)) and it.id}
    used_cids = {tc.id for it in target_items if isinstance(it, AssistantItem) for tc in it.tool_calls if tc.id} | {it.call_id for it in target_items if isinstance(it, ToolResultItem) and it.call_id}
    remapped = 0
    active_remap: dict[str, collections.deque[str]] = collections.defaultdict(collections.deque)

    def _claim(val: str, pool: set[str]) -> str:
        nonlocal remapped
        if not val:
            return val
        if val not in pool:
            pool.add(val)
            return val
        remapped += 1
        while (cand := f"{val}_m{uuid.uuid4().hex[:4]}") in pool:
            pass
        pool.add(cand)
        return cand

    prepared: list[TranscriptItem] = []
    for it in divergence:
        match it:
            case UserItem(id=iid) | HarnessNote(id=iid):
                nid = _claim(iid, used_ids)
                prepared.append(replace(it, id=nid) if nid != iid else it)
            case AssistantItem(id=iid, tool_calls=calls):
                nid = _claim(iid, used_ids)
                new_calls = []
                for tc in calls:
                    ncid = _claim(tc.id, used_cids)
                    if tc.id:
                        active_remap[tc.id].append(ncid)
                    new_calls.append(replace(tc, id=ncid) if ncid != tc.id else tc)
                prepared.append(replace(it, id=nid, tool_calls=tuple(new_calls)) if (nid != iid or tuple(new_calls) != calls) else it)
            case ToolResultItem(id=iid, call_id=cid):
                nid = _claim(iid, used_ids)
                ncid = active_remap[cid].popleft() if (cid and active_remap.get(cid)) else (used_cids.add(cid) or cid if cid else cid)
                prepared.append(replace(it, id=nid, call_id=ncid) if (nid != iid or ncid != cid) else it)
            case CustomItem():
                prepared.append(it)
            case _ as unreachable:
                assert_never(unreachable)
    return prepared, remapped


def _compact_tool_outputs(items: Sequence[TranscriptItem], *, branch_session_id: str, prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS) -> tuple[list[TranscriptItem], int]:
    out: list[TranscriptItem] = []
    pruned = 0
    for it in items:
        if isinstance(it, ToolResultItem) and (len(it.output) > prune_min_chars or bool(it.attachments)):
            head = it.output[:_PRUNED_HEAD_CHARS].rstrip() + ("…" if len(it.output) > _PRUNED_HEAD_CHARS else "")
            where = f"full output: {it.output_path} / `mem session {branch_session_id}`" if it.output_path else f"full trace: `mem session {branch_session_id}`"
            att_note = f", {len(it.attachments)} attachment(s) omitted" if it.attachments else ""
            stub = f"[pruned during merge from {branch_session_id}: {len(it.output):,} chars, exit={it.exit_code}{att_note}; {where}]" + (f"\n{head}" if head else "")
            out.append(replace(it, output=stub, attachments=()))
            pruned += 1
        else:
            out.append(it)
    return out, pruned


def _inspect_branch_git_diff(branch: Session, *, last_applied_tree: str = "", target_workdir: Path | None = None) -> GitBranchDiff | None:
    if not (branch.meta.worktree_path or branch.meta.git_branch):
        return None
    target_head = ""
    if target_workdir is not None:
        with contextlib.suppress(WorktreeError):
            _, _, target_head, _, _ = detect_git_repo(target_workdir)
    return inspect_git_branch(branch.meta.worktree_path, base_commit=branch.meta.git_base_commit, base_tree=branch.meta.git_base_tree, last_applied_tree=last_applied_tree, target_head=target_head, git_branch=branch.meta.git_branch, repo_root=branch.meta.worktree_repo_root)


def _format_git_diff_oneliner(gdiff: GitBranchDiff | None, *, branch_id: str) -> str:
    if gdiff is None or gdiff.error or not gdiff.has_changes:
        return ""
    bits = [
        *([f"+{gdiff.commits_ahead} commit(s)"] if gdiff.commits_ahead else []),
        *([f"{gdiff.dirty_files} uncommitted"] if gdiff.dirty_files else []),
        *([f"{len(gdiff.files_changed)} file(s), +{gdiff.insertions}/-{gdiff.deletions}"] if gdiff.files_changed else []),
    ]
    return f"Git worktree: branch {gdiff.git_branch or gdiff.worktree_path} ({', '.join(bits)}; inspect via `btr diff {branch_id} --patch`)."


def _build_merge_payload(
    target: Session, branch: Session, divergence: Sequence[TranscriptItem], *,
    mode: MergeMode, summary: str | None = None, strip_meters: bool = True,
    prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS, git_note: str = "",
) -> tuple[list[TranscriptItem], str, int, int, int, int]:
    label = f"{branch.session_id} ({branch.meta.title})" if branch.meta.title else branch.session_id
    if mode == "squash":
        summary_text = (summary or "").strip() or _default_branch_summary(branch, divergence)
        note = HarnessNote(id=f"h_{uuid.uuid4().hex[:8]}", content=f"[merged branch {label} — {len(divergence)} item(s) squashed]:\n{summary_text}\n{f'{git_note}\n' if git_note else ''}(Full raw branch trace archived in memory.db; inspect via `mem session {branch.session_id}`.)")
        return [note], summary_text, len(divergence), 0, 0, 0
    filtered = [it for it in divergence if not (strip_meters and _is_meter_note(it))]
    stripped = len(divergence) - len(filtered)
    if not filtered:
        raise ValueError(f"branch {branch.session_id!r} has only harness meter notes after fork point")
    prepared, remapped = _validate_and_prepare_replay(target.transcript.items, filtered)
    if mode == "pruned":
        compacted, pruned = _compact_tool_outputs(prepared, branch_session_id=branch.session_id, prune_min_chars=prune_min_chars)
        summary_text = (summary or "").strip() or f"Pruned-replayed {len(compacted)} item(s) from {label} ({pruned} bulky tool output(s) compacted)"
        hdr = HarnessNote(id=f"h_{uuid.uuid4().hex[:8]}", content=f"[merged branch {label} via pruned-replay — {len(compacted)} item(s), {pruned} bulky tool output(s) compacted; inspect raw via `mem session {branch.session_id}`]")
        return [hdr, *compacted], summary_text, len(compacted), pruned, stripped, remapped
    summary_text = (summary or "").strip() or f"Replayed {len(prepared)} item(s) from {label}"
    hdr = HarnessNote(id=f"h_{uuid.uuid4().hex[:8]}", content=f"[merged branch {label} via replay — {len(prepared)} item(s)]")
    return [hdr, *prepared], summary_text, len(prepared), 0, stripped, remapped


def diff_branch(target: Session, branch: Session, *, force: bool = False, strip_meters: bool = True, prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS) -> BranchDiff:
    if target.session_id == branch.session_id:
        raise ValueError("cannot diff a session against itself")
    fork_idx, slice_start, _, cursor = _resolve_merge_slice(target, branch, force=force)
    all_div, pending = list(branch.transcript.items[fork_idx:]), list(branch.transcript.items[slice_start:])
    est_sq = est_pr = est_rp = 0
    replay_valid, replay_err = True, ""
    if pending:
        est_sq = _estimate_items_tokens(_build_merge_payload(target, branch, pending, mode="squash", strip_meters=strip_meters)[0])
        try:
            est_pr = _estimate_items_tokens(_build_merge_payload(target, branch, pending, mode="pruned", strip_meters=strip_meters, prune_min_chars=prune_min_chars)[0])
            est_rp = _estimate_items_tokens(_build_merge_payload(target, branch, pending, mode="replay", strip_meters=strip_meters)[0])
        except ValueError as exc:
            replay_valid, replay_err = False, str(exc)
    prior_tree = cursor.last_applied_tree if (cursor is not None and not force) else ""
    return BranchDiff(
        branch_session_id=branch.session_id, branch_title=branch.meta.title, parent_id=branch.meta.parent_id,
        fork_item_index=fork_idx, slice_start_index=slice_start, total_branch_items=len(branch.transcript.items),
        divergence_items=len(all_div), pending_items=len(pending), already_merged=(cursor is not None),
        last_merged_mode=cursor.mode if cursor else "", last_merged_at=cursor.merged_at if cursor else "",
        user_turns=sum(isinstance(it, UserItem) for it in pending),
        assistant_turns=sum(isinstance(it, AssistantItem) for it in pending),
        tool_calls=sum(len(it.tool_calls) for it in pending if isinstance(it, AssistantItem)),
        tool_results=sum(isinstance(it, ToolResultItem) for it in pending),
        est_tokens_squash=est_sq, est_tokens_pruned=est_pr, est_tokens_replay=est_rp,
        replay_valid=replay_valid, replay_error=replay_err,
        preview_items=tuple((i, it.role, _short_item_preview(it)) for i, it in enumerate(pending)),
        default_summary=_default_branch_summary(branch, pending) if pending else "",
        git_diff=_inspect_branch_git_diff(branch, last_applied_tree=prior_tree, target_workdir=target.workdir),
    )


def merge(
    target: Session, branch: Session, *, mode: MergeMode = "squash", summary: str | None = None,
    items_spec: str | None = None, force: bool = False, dry_run: bool = False, strip_meters: bool = True,
    prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS, git_action: GitIntegrateAction = "none",
    cleanup_worktree: bool = False, force_cleanup: bool = False, delete_branch: bool = False,
) -> MergeResult:
    if mode not in ("squash", "pruned", "replay"):
        raise ValueError(f"merge mode must be 'squash', 'pruned', or 'replay', got {mode!r}")
    if git_action not in ("none", "apply", "merge"):
        raise ValueError(f"git_action must be 'none', 'apply', or 'merge', got {git_action!r}")
    if target.session_id == branch.session_id:
        raise ValueError("cannot merge a session into itself")
    if git_action != "none" and not (branch.meta.worktree_path or branch.meta.git_branch):
        raise ValueError(f"branch {branch.session_id!r} has no associated git worktree/branch for git_action={git_action!r}")

    fork_idx, slice_start, is_inc, prior_cur = _resolve_merge_slice(target, branch, force=force)
    raw_div = list(branch.transcript.items[slice_start:])
    if not raw_div:
        if prior_cur is not None and not force:
            raise ValueError(f"branch {branch.session_id!r} is already up to date (merged up to item {prior_cur.last_merged_index}; pass --force to re-merge)")
        raise ValueError(f"branch {branch.session_id!r} has no new turns after fork point to merge")

    selected = _select_cherry_pick_items(raw_div, items_spec) if items_spec is not None else raw_div
    if not selected:
        raise ValueError(f"items selection {items_spec!r} matched no divergence items in {branch.session_id!r}")

    prior_tree = prior_cur.last_applied_tree if (prior_cur is not None and not force) else ""
    git_note = _format_git_diff_oneliner(_inspect_branch_git_diff(branch, last_applied_tree=prior_tree, target_workdir=target.workdir), branch_id=branch.session_id)
    to_append, summary_text, merged_count, pruned_tools, stripped_meters, remapped_ids = _build_merge_payload(
        target, branch, selected, mode=mode, summary=summary, strip_meters=strip_meters, prune_min_chars=prune_min_chars, git_note=git_note,
    )
    est_tokens = _estimate_items_tokens(to_append)

    git_res: GitIntegrateResult | None = None
    if git_action == "apply":
        git_res = apply_worktree_patch(target.workdir, worktree_path=branch.meta.worktree_path, base_commit=branch.meta.git_base_commit, base_tree=branch.meta.git_base_tree, last_applied_tree=prior_tree, git_branch=branch.meta.git_branch, repo_root=branch.meta.worktree_repo_root, dry_run=dry_run)
    elif git_action == "merge":
        git_res = merge_worktree_branch(target.workdir, worktree_path=branch.meta.worktree_path, base_commit=branch.meta.git_base_commit, git_branch=branch.meta.git_branch, repo_root=branch.meta.worktree_repo_root, dry_run=dry_run)

    cleanup_res: WorktreeCleanupResult | None = None
    if not dry_run:
        target.append_transcript(
            to_append, reason=f"Merged branch {branch.session_id} ({mode}, {merged_count} item(s)): {summary_text[:200]}",
            event_type=EventType.SESSION_MERGE,
            payload={
                "target_session_id": target.session_id, "branch_session_id": branch.session_id, "mode": mode,
                "fork_item_index": fork_idx, "slice_start_index": slice_start, "incremental": is_inc,
                "merged_items": merged_count, "pruned_tool_outputs": pruned_tools, "stripped_meters": stripped_meters,
                "remapped_ids": remapped_ids, "items_spec": items_spec or "", "est_tokens_added": est_tokens, "summary": summary_text,
                **({"git_action": git_res.action, "git_branch": git_res.git_branch, "git_summary": git_res.summary, **({"applied_tree": git_res.applied_tree} if git_res.applied_tree else {})} if git_res else {}),
            },
        )
        if items_spec is None:
            prev_total = prior_cur.merged_items if (prior_cur is not None and is_inc) else 0
            next_tree = git_res.applied_tree if (git_res and git_res.applied_tree) else (prior_cur.last_applied_tree if (prior_cur and is_inc) else "")
            _upsert_merge_cursor(target, MergeCursor(branch_session_id=branch.session_id, mode=mode, last_merged_item_id=_item_anchor_token(raw_div[-1]), last_merged_index=len(branch.transcript.items), merged_items=prev_total + merged_count, merged_at=utc_now_iso(), last_applied_tree=next_tree))
        if cleanup_worktree and branch.meta.worktree_path:
            try:
                cleanup_res = remove_git_worktree(branch.meta.worktree_path, repo_root=branch.meta.worktree_repo_root, git_branch=branch.meta.git_branch, force=bool(force_cleanup or git_action == "apply"), delete_branch=delete_branch, home=target.home)
            except WorktreeError as exc:
                cleanup_res = WorktreeCleanupResult(worktree_path=branch.meta.worktree_path, git_branch=branch.meta.git_branch, removed_worktree=False, deleted_branch=False, note=f"warning: post-merge worktree cleanup failed: {exc}")

    return MergeResult(
        branch_session_id=branch.session_id, mode=mode, fork_item_index=fork_idx, slice_start_index=slice_start,
        incremental=is_inc, dry_run=dry_run, merged_items=merged_count, pruned_tool_outputs=pruned_tools,
        stripped_meters=stripped_meters, remapped_ids=remapped_ids, est_tokens_added=est_tokens,
        summary=summary_text, git_result=git_res, worktree_cleanup=cleanup_res,
    )


def merge_many(
    target: Session, branches: Sequence[Session], *, mode: MergeMode = "squash", summary: str | None = None,
    force: bool = False, dry_run: bool = False, strip_meters: bool = True, prune_min_chars: int = _DEFAULT_PRUNE_MIN_CHARS,
) -> MultiMergeResult:
    if not branches:
        raise ValueError("merge_many requires at least one branch")
    if mode not in ("squash", "pruned", "replay"):
        raise ValueError(f"merge mode must be 'squash', 'pruned', or 'replay', got {mode!r}")
    unique: list[Session] = []
    seen: set[str] = set()
    for br in branches:
        if br.session_id == target.session_id:
            raise ValueError("cannot merge a session into itself")
        if br.session_id not in seen:
            seen.add(br.session_id)
            unique.append(br)

    if mode == "squash" and len(unique) > 1:
        merged_res: list[MergeResult] = []
        skipped: list[tuple[str, str]] = []
        sections: list[str] = []
        cursors: list[MergeCursor] = []
        for br in unique:
            fork_idx, slice_start, is_inc, prior_cur = _resolve_merge_slice(target, br, force=force)
            raw_div = list(br.transcript.items[slice_start:])
            if not raw_div:
                skipped.append((br.session_id, "already up to date" if prior_cur is not None else "no new turns after fork point"))
                continue
            stext = _default_branch_summary(br, raw_div)
            lbl = f"{br.session_id} ({br.meta.title})" if br.meta.title else br.session_id
            prior_tree = prior_cur.last_applied_tree if (prior_cur is not None and not force) else ""
            git_ln = _format_git_diff_oneliner(_inspect_branch_git_diff(br, last_applied_tree=prior_tree, target_workdir=target.workdir), branch_id=br.session_id)
            sections.append(f"### Branch {lbl} ({len(raw_div)} item(s))\n{stext}\n{f'{git_ln}\n' if git_ln else ''}(inspect raw: `mem session {br.session_id}`)")
            merged_res.append(MergeResult(branch_session_id=br.session_id, mode="squash", fork_item_index=fork_idx, slice_start_index=slice_start, incremental=is_inc, dry_run=dry_run, merged_items=len(raw_div), summary=stext))
            prev_total = prior_cur.merged_items if (prior_cur is not None and is_inc) else 0
            cursors.append(MergeCursor(branch_session_id=br.session_id, mode="squash", last_merged_item_id=_item_anchor_token(raw_div[-1]), last_merged_index=len(br.transcript.items), merged_items=prev_total + len(raw_div), merged_at=utc_now_iso(), last_applied_tree=prior_cur.last_applied_tree if (prior_cur and is_inc) else ""))
        if not merged_res:
            raise ValueError(f"no branches had new turns to merge ({'; '.join(f'{b}: {r}' for b, r in skipped)})")
        hdr = f"[merged {len(merged_res)} branch(es) via fan-in squash]" + (f": {summary.strip()}" if (summary and summary.strip()) else ":")
        note = HarnessNote(id=f"h_{uuid.uuid4().hex[:8]}", content=f"{hdr}\n\n" + "\n\n".join(sections))
        est = _estimate_items_tokens([note])
        if not dry_run:
            target.append_transcript([note], reason=f"Fan-in merged {len(merged_res)} branch(es): {', '.join(r.branch_session_id for r in merged_res)}", event_type=EventType.SESSION_MERGE, payload={"target_session_id": target.session_id, "branch_session_ids": [r.branch_session_id for r in merged_res], "mode": "squash", "fan_in": True, "merged_items": sum(r.merged_items for r in merged_res), "est_tokens_added": est})
            for cur in cursors:
                _upsert_merge_cursor(target, cur)
        return MultiMergeResult(merged=tuple(merged_res), skipped=tuple(skipped), mode="squash", dry_run=dry_run, est_tokens_added=est)

    seq_res: list[MergeResult] = []
    seq_skip: list[tuple[str, str]] = []
    for br in unique:
        _, slice_start, _, prior_cur = _resolve_merge_slice(target, br, force=force)
        if not br.transcript.items[slice_start:]:
            seq_skip.append((br.session_id, "already up to date" if prior_cur is not None else "no new turns after fork point"))
            continue
        seq_res.append(merge(target, br, mode=mode, force=force, dry_run=dry_run, strip_meters=strip_meters, prune_min_chars=prune_min_chars))
    if not seq_res:
        raise ValueError(f"no branches had new turns to merge ({'; '.join(f'{b}: {r}' for b, r in seq_skip)})")
    return MultiMergeResult(merged=tuple(seq_res), skipped=tuple(seq_skip), mode=mode, dry_run=dry_run, est_tokens_added=sum(r.est_tokens_added for r in seq_res))


def resolve_export_path(session: Session, explicit_path: str | None = None) -> Path:
    if explicit_path and explicit_path.strip():
        raw = Path(explicit_path.strip()).expanduser()
        return raw.resolve() if raw.is_absolute() else (session.workdir / raw).resolve()
    if session.config.export_dir:
        return Path(session.config.export_dir).expanduser().resolve() / f"{session.session_id}.md"
    return (session.workdir / f"{session.session_id}.md").resolve()


def export_markdown(session: Session, *, include_tools: bool = False) -> str:
    m = session.meta
    date_str = (_dt.datetime.fromtimestamp(m.t0, _dt.UTC) if m.t0 > 0 else _dt.datetime.now(_dt.UTC)).strftime("%Y-%m-%d")
    title = m.title or session.session_id
    j = lambda v: json.dumps(v, ensure_ascii=False)  # noqa: E731
    lines = ["---", f"session_id: {j(session.session_id)}", f"title: {j(title)}", f"model: {j(m.model or session.config.model or '')}", f"date: {date_str}", f"workdir: {j(str(session.workdir))}"]
    if m.parent_id:
        lines.append(f"parent_id: {j(m.parent_id)}")
    lines += ["---", "", f"# {title}", ""]
    blocks: list[str] = []
    for item in session.transcript.items:
        match item:
            case UserItem(content=content):
                if t := content.strip():
                    blocks.append(f"## User\n\n{t}")
            case AssistantItem(content=content, tool_calls=calls):
                parts = [*([t] if (t := content.strip()) else [])]
                if include_tools and calls:
                    parts.append("**Tool Calls**\n" + "\n".join(f"- `{tc.description}`: `{tc.command}`" if tc.description else f"- `{tc.command}`" for tc in calls))
                if parts:
                    blocks.append("## Assistant\n\n" + "\n\n".join(parts))
            case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out):
                if include_tools:
                    blocks.append(f"### Tool Result (`{cid}`, exit `{rc}`){f' — `{cmd}`' if cmd else ''}\n\n```text\n{out.rstrip(chr(10))}\n```")
            case HarnessNote(content=content):
                if include_tools and (t := content.strip()):
                    blocks.append(f"> {t}")
            case CustomItem(role=role, data=data):
                body = data["content"].strip() if isinstance(data.get("content"), str) else json.dumps(dict(data), ensure_ascii=False)
                if body:
                    blocks.append(f"## {role.title()}\n\n{body}")
            case _ as unreachable:
                assert_never(unreachable)
    lines.append("\n\n".join(blocks) if blocks else "*(No conversation turns yet.)*")
    return "\n".join(lines).rstrip() + "\n"
