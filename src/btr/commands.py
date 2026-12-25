"""Shared slash-command dispatcher and formatters consumed by both REPL (`cli.py`) and ACP (`acp.py`)."""
from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import session_ops
from .cli_schemas import (
    DiffArgs,
    ExportArgs,
    ForkArgs,
    MergeArgs,
    parse_diff_args,
    parse_export_args,
    parse_fork_args,
    parse_merge_args,
    parse_tree_args,
)
from .config import write_bytes_atomic
from .memory.lineage import format_session_tree
from .render import sanitize_terminal_text
from .runtime import SessionRuntime
from .session import InvalidSessionIdError, Session, SessionBusy
from .shell import ShellNotFoundError
from .transcript import TranscriptValidationError
from .worktree import WorktreeError

__all__ = [
    "SHARED_SLASH_COMMANDS",
    "DiffArgs",
    "ExportArgs",
    "ForkArgs",
    "MergeArgs",
    "SlashCommandResult",
    "dispatch_slash_command",
    "format_branch_diff",
    "format_context_summary",
    "format_merge_message",
    "format_merge_meta",
    "parse_diff_args",
    "parse_export_args",
    "parse_fork_args",
    "parse_merge_args",
    "run_diff_command",
    "run_export_command",
    "run_merge_command",
]

SHARED_SLASH_COMMANDS = frozenset({"/context", "/rename", "/model", "/export", "/merge", "/diff", "/tree", "/rewind", "/fork"})


@dataclass(slots=True, frozen=True, kw_only=True)
class SlashCommandResult:
    handled: bool = True
    message: str = ""
    is_error: bool = False
    meta: dict[str, Any] | None = None
    update_meta: dict[str, Any] | None = None
    new_runtime: SessionRuntime | None = None
    old_session_id: str = ""
    rewound_prompt: str = ""


def format_context_summary(runtime: SessionRuntime, *, show_thinking: bool | None = None, sanitize: bool = True) -> str:
    clean = sanitize_terminal_text if sanitize else (lambda s: s)
    related = runtime.related_sessions(limit=8)
    children_ids = [clean(str(r["session_id"])) for r in related["children"]]
    sibling_ids = [clean(str(r["session_id"])) for r in related["siblings"]]
    meta = runtime.session.meta if runtime.session is not None else None

    lines = [f"session:    {runtime.session_id}", f"title:      {clean(runtime.title) or '(untitled)'}"]
    if parent := clean(runtime.parent_id):
        lines.append(f"parent:     {parent}")
    if meta and meta.cache_origin_session_id:
        lines.append(f"cache_root: {clean(meta.cache_origin_session_id)} (prefix-shared)")
    if meta and meta.git_branch:
        lines.append(f"git_branch: {clean(meta.git_branch)}")
    if meta and meta.worktree_path:
        lines.append(f"worktree:   {clean(meta.worktree_path)}")
    if children_ids:
        lines.append(f"children:   {', '.join(children_ids)}  (inspect via `mem session <id>` or `/tree`)")
    if sibling_ids:
        lines.append(f"siblings:   {', '.join(sibling_ids)}  (inspect via `mem session <id>` or `/tree`)")
    if meta and meta.merged_branches:
        labels = [f"{clean(c.branch_session_id)} ({clean(c.mode)})" for c in meta.merged_branches[:6]]
        extra = f" (+{len(meta.merged_branches) - 6} more)" if len(meta.merged_branches) > 6 else ""
        lines.append(f"merged:     {', '.join(labels)}{extra}")
    lines += [
        f"backend:    {runtime.provider.name} ({runtime.shell.shell_name})",
        f"model:      {clean(runtime.model) or f'({runtime.provider.name} default)'}",
        *([f"thinking:   {'on' if show_thinking else 'off'}"] if show_thinking is not None else []),
        f"transcript: {clean(str(runtime.transcript_path))}",
        f"memory_db:  {clean(str(runtime.db_path))}",
        f"items:      {len(runtime.session.transcript.items) if runtime.session is not None else 0}",
        f"meter:      {clean(runtime.session.status_line()) if runtime.session is not None else '[btr] (not started yet)'}",
    ]
    return "\n".join(lines)


def format_branch_diff(diff: session_ops.BranchDiff, *, sanitize: bool = True) -> str:
    clean = sanitize_terminal_text if sanitize else (lambda s: s)
    lines = [
        f"Branch:  {clean(diff.branch_session_id)}  ({clean(diff.branch_title) or '(untitled)'})",
        f"Slice:   fork@{diff.fork_item_index}, slice@{diff.slice_start_index} | {diff.pending_items} pending of {diff.divergence_items} post-fork item(s) (branch total: {diff.total_branch_items})",
        f"Status:  previously merged ({clean(diff.last_merged_mode)} at {clean(diff.last_merged_at)})" if diff.already_merged else "Status:  unmerged",
    ]

    def _git_lines() -> list[str]:
        if (gd := diff.git_diff) is None:
            return []
        br = clean(gd.git_branch) or "(detached)"
        if gd.error:
            return ["Git worktree:", f"  branch:   {br}  ({clean(gd.error)})"]
        out = [
            "Git worktree:",
            f"  branch:   {br}  (base {clean(gd.base_commit[:8]) if gd.base_commit else '?'} | +{gd.commits_ahead} commit(s), {gd.dirty_files} dirty file(s), worktree {'active' if gd.worktree_exists else 'removed'})",
            *([f"  path:     {clean(gd.worktree_path)}"] if gd.worktree_path else []),
            *(f"  commit:   {clean(s)}" for s in gd.commit_subjects[:6]),
            *([f"  ... (+{len(gd.commit_subjects) - 6} more commit(s))"] if len(gd.commit_subjects) > 6 else []),
        ]
        if gd.files_changed:
            out.append(f"  changes:  {len(gd.files_changed)} file(s), +{gd.insertions}/-{gd.deletions}")
            out += [f"    {clean(ln)}" for ln in gd.diff_stat.splitlines()[:12]]
        else:
            out.append("  changes:  (clean — no git diff vs base)")
        return out

    if diff.pending_items == 0:
        return "\n".join([*lines, "Pending: (up to date — no new items to merge; pass --force to inspect full divergence)", *_git_lines()])

    lines.append(f"Turns:   {diff.user_turns} user, {diff.assistant_turns} assistant, {diff.tool_calls} tool call(s), {diff.tool_results} tool result(s)")
    if diff.replay_valid:
        base = max(1, diff.est_tokens_replay)
        sq = round((1.0 - diff.est_tokens_squash / base) * 100.0, 1) if diff.est_tokens_replay else 0.0
        pr = round((1.0 - diff.est_tokens_pruned / base) * 100.0, 1) if diff.est_tokens_replay else 0.0
        lines.append(f"Budgets: squash ~{diff.est_tokens_squash:,} tok ({sq:+.1f}% saved) | pruned ~{diff.est_tokens_pruned:,} tok ({pr:+.1f}% saved) | replay ~{diff.est_tokens_replay:,} tok")
    else:
        lines.append(f"Budgets: squash ~{diff.est_tokens_squash:,} tok | pruned/replay invalid ({clean(diff.replay_error)})")

    lines += [
        "Items (pass `--items <spec>` to cherry-pick):",
        *(f"  [{idx}] {clean(role):9s} {clean(prev)}" for idx, role, prev in diff.preview_items[:20]),
        *([f"  ... (+{len(diff.preview_items) - 20} more item(s))"] if len(diff.preview_items) > 20 else []),
        *_git_lines(),
    ]
    return "\n".join(lines)


def run_export_command(runtime: SessionRuntime, rest: str) -> tuple[Path, str]:
    if runtime.session is None:
        raise ValueError("(nothing to export yet — submit a prompt first)")
    parsed = parse_export_args(rest)
    dest = session_ops.resolve_export_path(runtime.session, parsed.explicit_path)
    write_bytes_atomic(dest, session_ops.export_markdown(runtime.session, include_tools=parsed.include_tools).encode("utf-8"))
    return dest, ("full" if parsed.include_tools else "prose")


def run_diff_command(
    runtime: SessionRuntime,
    rest: str,
    *,
    resolve_open_branch: Callable[[str], Session | None] | None = None,
) -> session_ops.BranchDiff:
    if runtime.session is None:
        raise ValueError("(submit a prompt first before diffing a branch)")
    parsed = parse_diff_args(rest)
    bid = runtime.store.resolve(parsed.branch_query)
    if bid == runtime.session_id:
        raise ValueError("cannot diff a session against itself.")
    if resolve_open_branch is not None and (open_sess := resolve_open_branch(bid)) is not None:
        return session_ops.diff_branch(runtime.session, open_sess, force=parsed.force)
    with runtime.store.open_readonly(bid) as branch_sess:
        return session_ops.diff_branch(runtime.session, branch_sess, force=parsed.force)


def run_merge_command(
    runtime: SessionRuntime,
    rest: str,
    *,
    resolve_open_branch: Callable[[str], Session | None] | None = None,
) -> session_ops.MergeResult | session_ops.MultiMergeResult:
    if runtime.session is None:
        raise ValueError("(submit a prompt first before merging a branch)")
    parsed = parse_merge_args(rest)
    branch_ids = [runtime.store.resolve(q) for q in parsed.all_branch_queries]
    if any(bid == runtime.session_id for bid in branch_ids):
        raise ValueError("cannot merge a session into itself.")

    def _open(stack: contextlib.ExitStack, bid: str) -> Session:
        if resolve_open_branch is not None and (open_sess := resolve_open_branch(bid)) is not None:
            return open_sess
        return stack.enter_context(runtime.store.open_readonly(bid))

    with contextlib.ExitStack() as stack:
        if len(branch_ids) == 1:
            return session_ops.merge(
                runtime.session,
                _open(stack, branch_ids[0]),
                mode=parsed.mode,
                summary=parsed.summary,
                items_spec=parsed.items_spec,
                force=parsed.force,
                dry_run=parsed.dry_run,
                git_action=parsed.git_action,
                cleanup_worktree=parsed.cleanup_worktree,
                force_cleanup=bool(parsed.force_cleanup or parsed.git_action == "apply"),
                delete_branch=parsed.delete_branch,
            )
        return session_ops.merge_many(
            runtime.session,
            [_open(stack, bid) for bid in branch_ids],
            mode=parsed.mode,
            summary=parsed.summary,
            force=parsed.force,
            dry_run=parsed.dry_run,
        )


def format_merge_message(merged: session_ops.MergeResult | session_ops.MultiMergeResult) -> str:
    verb = "[dry-run] Would merge" if merged.dry_run else "Merged"
    if isinstance(merged, session_ops.MultiMergeResult):
        return "\n".join([
            f"{verb} {len(merged.merged)} branch(es) ({merged.mode}, ~{merged.est_tokens_added:,} tok):",
            *(f"  + {m.branch_session_id} ({m.merged_items} item(s) from fork@{m.fork_item_index}{', incremental' if m.incremental else ''})" for m in merged.merged),
            *(f"  - skipped {bid}: {reason}" for bid, reason in merged.skipped),
        ])
    extras = [
        *(["incremental"] if merged.incremental else []),
        *([f"pruned {merged.pruned_tool_outputs} tool output(s)"] if merged.pruned_tool_outputs else []),
        *([f"~{merged.est_tokens_added:,} tok"] if merged.est_tokens_added else []),
    ]
    extra_str = (", " + ", ".join(extras)) if extras else ""
    msg = f"{verb} {merged.branch_session_id} ({merged.mode}, {merged.merged_items} item(s) from fork index {merged.fork_item_index}{extra_str})."
    if merged.git_result is not None:
        msg += f"\nGit: {merged.git_result.summary}"
    if cl := merged.worktree_cleanup:
        bits = [
            *([f"removed worktree {cl.worktree_path}"] if cl.removed_worktree else []),
            *([f"deleted branch {cl.git_branch}"] if cl.deleted_branch else []),
            *([cl.note] if cl.note else []),
        ]
        if bits:
            msg += f"\nCleanup: {'; '.join(bits)}"
    return msg


def format_merge_meta(merged: session_ops.MergeResult | session_ops.MultiMergeResult) -> dict[str, Any]:
    if isinstance(merged, session_ops.MultiMergeResult):
        return {
            "mergedBranchIds": [m.branch_session_id for m in merged.merged],
            "skippedBranches": [{"branchId": b, "reason": r} for b, r in merged.skipped],
            "mode": merged.mode, "dryRun": merged.dry_run, "estTokensAdded": merged.est_tokens_added,
        }
    out: dict[str, Any] = {
        "mergedBranchId": merged.branch_session_id, "mode": merged.mode, "dryRun": merged.dry_run,
        "mergedItems": merged.merged_items, "incremental": merged.incremental, "estTokensAdded": merged.est_tokens_added,
    }
    if merged.git_result is not None:
        out.update(gitAction=merged.git_result.action, gitBranch=merged.git_result.git_branch, gitSummary=merged.git_result.summary)
    if merged.worktree_cleanup is not None:
        out.update(worktreeRemoved=merged.worktree_cleanup.removed_worktree, gitBranchDeleted=merged.worktree_cleanup.deleted_branch)
    return out


def _run_tree_command(runtime: SessionRuntime, rest: str, *, sanitize: bool) -> str:
    opts = parse_tree_args(rest)
    if opts.show_all:
        if runtime.session is not None and runtime.session.store is not None:
            tree = runtime.session.store.session_tree(None, source=runtime.session.memory_source, limit=opts.limit)
        else:
            from .memory.reader import MemoryReader

            if not runtime.db_path.is_file():
                return "(no saved sessions yet)"
            with MemoryReader(runtime.db_path) as reader:
                tree = reader.session_tree(None, source="btr", limit=opts.limit)
        return format_session_tree(tree, current_session_id=runtime.session_id, sanitize=sanitize)
    if runtime.session is None:
        return "(session not materialized yet — submit a prompt first or run `/tree --all`)"
    return format_session_tree(runtime.session_tree(limit=opts.limit), current_session_id=runtime.session_id, sanitize=sanitize)


def _err_result(exc: Exception) -> SlashCommandResult:
    msg = str(exc)
    return SlashCommandResult(message=msg, is_error=not msg.startswith("Usage:"))


def dispatch_slash_command(
    cmd: str,
    rest: str,
    runtime: SessionRuntime,
    *,
    show_thinking: bool | None = None,
    sanitize: bool = True,
    resolve_open_branch: Callable[[str], Session | None] | None = None,
    choose_rewind_turn: Callable[[list[tuple[int, str]]], int | None] | None = None,
) -> SlashCommandResult:
    match cmd:
        case "/context":
            return SlashCommandResult(message=format_context_summary(runtime, show_thinking=show_thinking, sanitize=sanitize))
        case "/rename":
            if not rest:
                return SlashCommandResult(message="Usage: /rename <new title>")
            try:
                return SlashCommandResult(message=f"Renamed session {runtime.session_id} -> {runtime.rename(rest)!r}")
            except ValueError as exc:
                return SlashCommandResult(message=str(exc), is_error=True)
        case "/model":
            default_lbl = f"({runtime.provider.name} default)"
            if not rest:
                return SlashCommandResult(message=f"model: {runtime.model or default_lbl}")
            return SlashCommandResult(message=f"Switched model to: {runtime.set_model(rest) or default_lbl}")
        case "/export":
            if runtime.session is None:
                return SlashCommandResult(message="(nothing to export yet — submit a prompt first)")
            try:
                dest, mode_lbl = run_export_command(runtime, rest)
            except ValueError as exc:
                return _err_result(exc)
            except OSError as exc:
                return SlashCommandResult(message=f"failed to export session: {exc}", is_error=True)
            return SlashCommandResult(message=f"Exported ({mode_lbl}) to {dest}", meta={"exportPath": str(dest)})
        case "/diff":
            if runtime.session is None:
                return SlashCommandResult(message="(submit a prompt first before diffing a branch)")
            try:
                diff = run_diff_command(runtime, rest, resolve_open_branch=resolve_open_branch)
            except (FileNotFoundError, InvalidSessionIdError, SessionBusy, TranscriptValidationError, ValueError, OSError) as exc:
                return _err_result(exc)
            return SlashCommandResult(
                message=format_branch_diff(diff, sanitize=sanitize),
                meta={
                    "branchId": diff.branch_session_id, "pendingItems": diff.pending_items,
                    "estTokensSquash": diff.est_tokens_squash, "estTokensPruned": diff.est_tokens_pruned, "estTokensReplay": diff.est_tokens_replay,
                },
            )
        case "/tree":
            try:
                return SlashCommandResult(message=_run_tree_command(runtime, rest, sanitize=sanitize))
            except (ValueError, OSError) as exc:
                return _err_result(exc)
        case "/merge":
            if runtime.session is None:
                return SlashCommandResult(message="(submit a prompt first before merging a branch)")
            try:
                merged = run_merge_command(runtime, rest, resolve_open_branch=resolve_open_branch)
            except (FileNotFoundError, InvalidSessionIdError, SessionBusy, TranscriptValidationError, WorktreeError, ValueError, OSError) as exc:
                return _err_result(exc)
            return SlashCommandResult(message=format_merge_message(merged), meta=format_merge_meta(merged))
        case "/rewind":
            turns = runtime.session.list_user_turns() if runtime.session is not None else []
            if runtime.session is None or not turns:
                return SlashCommandResult(message="(no user turns in transcript to rewind)")
            if rest:
                try:
                    choice_num: int | None = int(rest)
                except ValueError:
                    return SlashCommandResult(message="Usage: /rewind [turn_number]")
            elif choose_rewind_turn is not None:
                if (choice_num := choose_rewind_turn(turns)) is None:
                    return SlashCommandResult(message="")
            else:
                return SlashCommandResult(message="Usage: /rewind <turn_number>\n\n" + "\n".join(f"{n}. {prev[:80]}" for n, prev in turns))
            try:
                rw = session_ops.rewind(runtime.session, choice_num)
            except ValueError as exc:
                return SlashCommandResult(message=str(exc), is_error=True)
            return SlashCommandResult(
                message=f"Rewound before prompt #{rw.turn_number} (removed {rw.removed_items} items, {rw.remaining_items} remaining; history preserved in memory.db).",
                rewound_prompt=rw.rewound_prompt,
            )
        case "/fork":
            old_id = runtime.session_id
            try:
                fa = parse_fork_args(rest)
                forked = runtime.spawn_fork(
                    title=fa.title, preserve_cache=fa.preserve_cache,
                    worktree=fa.worktree, worktree_branch=fa.worktree_branch, copy_dirty=fa.copy_dirty,
                )
            except (ValueError, OSError, ShellNotFoundError, WorktreeError) as exc:
                return _err_result(exc)
            cache_shared = bool(fa.preserve_cache and forked.session is not None and forked.session.meta.cache_origin_session_id)
            wt_branch = forked.session.meta.git_branch if forked.session is not None else ""
            wt_path = forked.session.meta.worktree_path if forked.session is not None else ""
            meta_out: dict[str, Any] = {"forkedSessionId": forked.session_id, "cacheShared": cache_shared}
            if wt_branch:
                meta_out["gitBranch"] = wt_branch
            if wt_path:
                meta_out["worktreePath"] = wt_path
            wt_suffix = f", worktree: {wt_branch} @ {wt_path}" if wt_branch else ""
            return SlashCommandResult(
                message=f"Forked {old_id} -> {forked.session_id} (title: {forked.title!r}, {'cache-shared' if cache_shared else 'fresh-cache'}{wt_suffix}).",
                new_runtime=forked, old_session_id=old_id, meta=meta_out,
                update_meta={"btr_forked_session_id": forked.session_id, "btr_parent_session_id": old_id},
            )
        case _:
            return SlashCommandResult(handled=False)
