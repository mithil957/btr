"""Shared slash-command parsers and dispatcher consumed by both REPL (`cli.py`) and ACP (`acp.py`)."""
from __future__ import annotations

import contextlib
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import session_ops
from .config import write_bytes_atomic
from .memory.lineage import format_session_tree
from .render import sanitize_terminal_text
from .runtime import SessionRuntime
from .session import InvalidSessionIdError, Session, SessionBusy
from .shell import ShellNotFoundError
from .transcript import TranscriptValidationError
from .worktree import GitIntegrateAction, WorktreeError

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

SHARED_SLASH_COMMANDS = frozenset(
    {"/context", "/rename", "/model", "/export", "/merge", "/diff", "/tree", "/rewind", "/fork"}
)

_MERGE_USAGE = (
    'Usage: /merge <branch_id...> [--mode squash|pruned|replay | --pruned | --replay] '
    '[--summary "..."] [--items SPEC] [--git-apply | --git-merge] '
    '[--cleanup-worktree [--force-cleanup] [--delete-branch]] [--force] [--dry-run]'
)
_DIFF_USAGE = "Usage: /diff <branch_id> [--force]"
_FORK_USAGE = "Usage: /fork [title] [--worktree [-b BRANCH] [--copy-dirty]] [--no-cache]"
_TREE_USAGE = "Usage: /tree [--all] [--limit N]"
_EXPORT_USAGE = "Usage: /export [path.md] [--full]"


@dataclass(slots=True, frozen=True, kw_only=True)
class ExportArgs:
    explicit_path: str | None = None
    include_tools: bool = False


@dataclass(slots=True, frozen=True, kw_only=True)
class ForkArgs:
    title: str | None = None
    preserve_cache: bool = True
    worktree: bool = False
    worktree_branch: str | None = None
    copy_dirty: bool = False


@dataclass(slots=True, frozen=True, kw_only=True)
class DiffArgs:
    branch_query: str
    force: bool = False


@dataclass(slots=True, frozen=True, kw_only=True)
class MergeArgs:
    branch_query: str
    branch_queries: tuple[str, ...] = ()
    replay: bool = False
    mode: session_ops.MergeMode = "squash"
    summary: str | None = None
    items_spec: str | None = None
    force: bool = False
    dry_run: bool = False
    git_action: GitIntegrateAction = "none"
    cleanup_worktree: bool = False
    force_cleanup: bool = False
    delete_branch: bool = False

    @property
    def all_branch_queries(self) -> tuple[str, ...]:
        return self.branch_queries if self.branch_queries else (self.branch_query,)


@dataclass(slots=True, frozen=True, kw_only=True)
class SlashCommandResult:
    """Result of executing one shared slash command against a `SessionRuntime`."""

    handled: bool = True
    message: str = ""
    is_error: bool = False
    meta: dict[str, Any] | None = None
    update_meta: dict[str, Any] | None = None
    new_runtime: SessionRuntime | None = None
    old_session_id: str = ""
    rewound_prompt: str = ""


def parse_export_args(rest: str) -> ExportArgs:
    """Parse `/export [path.md] [--full]` consistently across REPL and ACP."""
    tokens = shlex.split(rest) if rest else []
    include_tools = False
    explicit_path: str | None = None
    for tok in tokens:
        if tok == "--full":
            include_tools = True
        elif tok.startswith("-"):
            raise ValueError(f"{_EXPORT_USAGE} (unknown flag {tok!r})")
        elif explicit_path is None:
            explicit_path = tok
        else:
            raise ValueError(_EXPORT_USAGE)
    return ExportArgs(explicit_path=explicit_path, include_tools=include_tools)


def parse_fork_args(rest: str) -> ForkArgs:
    """Parse `/fork [title...] [--worktree] [--branch NAME] [--copy-dirty] [--no-cache]`."""
    stripped = rest.strip()
    if not stripped:
        return ForkArgs(title=None, preserve_cache=True)
    preserve_cache = True
    worktree = False
    worktree_branch: str | None = None
    copy_dirty = False
    # Try shlex first so quoted titles work, falling back to whitespace split for unquoted apostrophes.
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        tokens = stripped.split()
    title_parts: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("--no-cache", "--fresh-cache"):
            preserve_cache = False
            i += 1
        elif tok == "--cache":
            preserve_cache = True
            i += 1
        elif tok in ("--worktree", "-w"):
            worktree = True
            i += 1
        elif tok == "--copy-dirty":
            copy_dirty = True
            worktree = True
            i += 1
        elif tok in ("--branch", "--worktree-branch", "-b"):
            if i + 1 >= len(tokens):
                raise ValueError(_FORK_USAGE)
            worktree_branch = tokens[i + 1]
            worktree = True
            i += 2
        elif tok.startswith("--branch=") or tok.startswith("--worktree-branch="):
            worktree_branch = tok.split("=", 1)[1]
            worktree = True
            i += 1
        elif tok.startswith("-"):
            raise ValueError(f"{_FORK_USAGE} (unknown flag {tok!r})")
        else:
            title_parts.append(tok)
            i += 1
    title = " ".join(title_parts).strip() or None
    return ForkArgs(
        title=title,
        preserve_cache=preserve_cache,
        worktree=worktree,
        worktree_branch=worktree_branch,
        copy_dirty=copy_dirty,
    )


def parse_diff_args(rest: str) -> DiffArgs:
    """Parse `/diff <branch_id> [--force]` consistently across REPL and ACP."""
    tokens = shlex.split(rest) if rest else []
    branch_query: str | None = None
    force = False
    for tok in tokens:
        if tok == "--force":
            force = True
        elif tok.startswith("-"):
            raise ValueError(f"{_DIFF_USAGE} (unknown flag {tok!r})")
        elif branch_query is None:
            branch_query = tok
        else:
            raise ValueError(_DIFF_USAGE)
    if not branch_query:
        raise ValueError(_DIFF_USAGE)
    return DiffArgs(branch_query=branch_query, force=force)


def parse_merge_args(rest: str) -> MergeArgs:
    """Parse `/merge <branch_id...> [--mode squash|pruned|replay | --pruned | --replay] ...`."""
    tokens = shlex.split(rest) if rest else []
    branch_queries: list[str] = []
    chosen_mode: session_ops.MergeMode | None = None
    summary: str | None = None
    items_spec: str | None = None
    force = False
    dry_run = False
    git_action: GitIntegrateAction = "none"
    cleanup_worktree = False
    force_cleanup = False
    delete_branch = False

    def _set_git_action(new_action: GitIntegrateAction) -> None:
        nonlocal git_action
        if git_action != "none" and git_action != new_action:
            raise ValueError(f"{_MERGE_USAGE} (cannot combine --git-apply and --git-merge)")
        git_action = new_action

    def _set_mode(new_mode: session_ops.MergeMode) -> None:
        nonlocal chosen_mode
        if chosen_mode is not None and chosen_mode != new_mode:
            raise ValueError(f"{_MERGE_USAGE} (conflicting modes {chosen_mode!r} vs {new_mode!r})")
        chosen_mode = new_mode

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--replay":
            _set_mode("replay")
            i += 1
        elif tok == "--pruned":
            _set_mode("pruned")
            i += 1
        elif tok == "--squash":
            _set_mode("squash")
            i += 1
        elif tok == "--mode":
            if i + 1 >= len(tokens):
                raise ValueError(_MERGE_USAGE)
            val = tokens[i + 1].strip().lower()
            if val not in ("squash", "pruned", "replay"):
                raise ValueError(f"{_MERGE_USAGE} (invalid mode {val!r})")
            _set_mode(val)  # type: ignore[arg-type]
            i += 2
        elif tok.startswith("--mode="):
            val = tok.split("=", 1)[1].strip().lower()
            if val not in ("squash", "pruned", "replay"):
                raise ValueError(f"{_MERGE_USAGE} (invalid mode {val!r})")
            _set_mode(val)  # type: ignore[arg-type]
            i += 1
        elif tok == "--summary":
            if i + 1 >= len(tokens):
                raise ValueError(_MERGE_USAGE)
            summary = tokens[i + 1]
            i += 2
        elif tok.startswith("--summary="):
            summary = tok.split("=", 1)[1]
            i += 1
        elif tok == "--items":
            if i + 1 >= len(tokens):
                raise ValueError(_MERGE_USAGE)
            items_spec = tokens[i + 1]
            i += 2
        elif tok.startswith("--items="):
            items_spec = tok.split("=", 1)[1]
            i += 1
        elif tok == "--force":
            force = True
            i += 1
        elif tok == "--dry-run":
            dry_run = True
            i += 1
        elif tok == "--git-apply":
            _set_git_action("apply")
            i += 1
        elif tok == "--git-merge":
            _set_git_action("merge")
            i += 1
        elif tok == "--cleanup-worktree":
            cleanup_worktree = True
            i += 1
        elif tok == "--force-cleanup":
            force_cleanup = True
            cleanup_worktree = True
            i += 1
        elif tok == "--delete-branch":
            delete_branch = True
            cleanup_worktree = True
            i += 1
        elif tok.startswith("-"):
            raise ValueError(f"{_MERGE_USAGE} (unknown flag {tok!r})")
        else:
            branch_queries.append(tok)
            i += 1

    if not branch_queries:
        raise ValueError(_MERGE_USAGE)
    if len(branch_queries) > 1 and items_spec is not None:
        raise ValueError(f"{_MERGE_USAGE} (--items cannot be combined with multiple branches)")
    if len(branch_queries) > 1 and (git_action != "none" or cleanup_worktree):
        raise ValueError(
            f"{_MERGE_USAGE} (--git-apply/--git-merge/--cleanup-worktree require a single branch)"
        )

    effective_mode: session_ops.MergeMode = chosen_mode if chosen_mode is not None else "squash"
    return MergeArgs(
        branch_query=branch_queries[0],
        branch_queries=tuple(branch_queries),
        replay=(effective_mode == "replay"),
        mode=effective_mode,
        summary=summary,
        items_spec=items_spec,
        force=force,
        dry_run=dry_run,
        git_action=git_action,
        cleanup_worktree=cleanup_worktree,
        force_cleanup=force_cleanup,
        delete_branch=delete_branch,
    )


def format_context_summary(
    runtime: SessionRuntime,
    *,
    show_thinking: bool | None = None,
    sanitize: bool = True,
) -> str:
    """Format the `/context` metadata block shared by REPL and ACP."""
    clean = sanitize_terminal_text if sanitize else (lambda s: s)
    parent = clean(runtime.parent_id)
    related = runtime.related_sessions(limit=8)
    children_ids = [clean(str(r["session_id"])) for r in related["children"]]
    sibling_ids = [clean(str(r["session_id"])) for r in related["siblings"]]

    lines = [
        f"session:    {runtime.session_id}",
        f"title:      {clean(runtime.title) or '(untitled)'}",
    ]
    if parent:
        lines.append(f"parent:     {parent}")
    if runtime.session is not None and runtime.session.meta.cache_origin_session_id:
        origin = clean(runtime.session.meta.cache_origin_session_id)
        lines.append(f"cache_root: {origin} (prefix-shared)")
    if runtime.session is not None and runtime.session.meta.git_branch:
        lines.append(f"git_branch: {clean(runtime.session.meta.git_branch)}")
    if runtime.session is not None and runtime.session.meta.worktree_path:
        lines.append(f"worktree:   {clean(runtime.session.meta.worktree_path)}")
    if children_ids:
        lines.append(f"children:   {', '.join(children_ids)}  (inspect via `mem session <id>` or `/tree`)")
    if sibling_ids:
        lines.append(f"siblings:   {', '.join(sibling_ids)}  (inspect via `mem session <id>` or `/tree`)")
    if runtime.session is not None and runtime.session.meta.merged_branches:
        merged_labels = [
            f"{clean(c.branch_session_id)} ({clean(c.mode)})"
            for c in runtime.session.meta.merged_branches[:6]
        ]
        extra = (
            f" (+{len(runtime.session.meta.merged_branches) - 6} more)"
            if len(runtime.session.meta.merged_branches) > 6
            else ""
        )
        lines.append(f"merged:     {', '.join(merged_labels)}{extra}")
    lines.append(f"backend:    {runtime.provider.name} ({runtime.shell.shell_name})")
    lines.append(f"model:      {clean(runtime.model) or f'({runtime.provider.name} default)'}")
    if show_thinking is not None:
        lines.append(f"thinking:   {'on' if show_thinking else 'off'}")
    items_count = len(runtime.session.transcript.items) if runtime.session is not None else 0
    meter = (
        clean(runtime.session.status_line())
        if runtime.session is not None
        else "[btr] (not started yet)"
    )
    lines.extend(
        [
            f"transcript: {clean(str(runtime.transcript_path))}",
            f"memory_db:  {clean(str(runtime.db_path))}",
            f"items:      {items_count}",
            f"meter:      {meter}",
        ]
    )
    return "\n".join(lines)


def format_branch_diff(diff: session_ops.BranchDiff, *, sanitize: bool = True) -> str:
    """Format a `BranchDiff` into a readable comparison with mode budgets and cherry-pick indices."""
    clean = sanitize_terminal_text if sanitize else (lambda s: s)
    title = clean(diff.branch_title) or "(untitled)"
    lines = [
        f"Branch:  {clean(diff.branch_session_id)}  ({title})",
        (
            f"Slice:   fork@{diff.fork_item_index}, slice@{diff.slice_start_index} | "
            f"{diff.pending_items} pending of {diff.divergence_items} post-fork item(s) "
            f"(branch total: {diff.total_branch_items})"
        ),
    ]
    if diff.already_merged:
        lines.append(f"Status:  previously merged ({clean(diff.last_merged_mode)} at {clean(diff.last_merged_at)})")
    else:
        lines.append("Status:  unmerged")

    def _append_git_section() -> None:
        gd = diff.git_diff
        if gd is None:
            return
        lines.append("Git worktree:")
        br_lbl = clean(gd.git_branch) or "(detached)"
        base_short = clean(gd.base_commit[:8]) if gd.base_commit else "?"
        if gd.error:
            lines.append(f"  branch:   {br_lbl}  ({clean(gd.error)})")
            return
        wt_state = "active" if gd.worktree_exists else "removed"
        lines.append(
            f"  branch:   {br_lbl}  (base {base_short} | +{gd.commits_ahead} commit(s), "
            f"{gd.dirty_files} dirty file(s), worktree {wt_state})"
        )
        if gd.worktree_path:
            lines.append(f"  path:     {clean(gd.worktree_path)}")
        if gd.commit_subjects:
            for subj in gd.commit_subjects[:6]:
                lines.append(f"  commit:   {clean(subj)}")
            if len(gd.commit_subjects) > 6:
                lines.append(f"  ... (+{len(gd.commit_subjects) - 6} more commit(s))")
        if gd.files_changed:
            lines.append(
                f"  changes:  {len(gd.files_changed)} file(s), +{gd.insertions}/-{gd.deletions}"
            )
            if gd.diff_stat:
                for stat_ln in gd.diff_stat.splitlines()[:12]:
                    lines.append(f"    {clean(stat_ln)}")
        else:
            lines.append("  changes:  (clean — no git diff vs base)")

    if diff.pending_items == 0:
        lines.append("Pending: (up to date — no new items to merge; pass --force to inspect full divergence)")
        _append_git_section()
        return "\n".join(lines)

    lines.append(
        f"Turns:   {diff.user_turns} user, {diff.assistant_turns} assistant, "
        f"{diff.tool_calls} tool call(s), {diff.tool_results} tool result(s)"
    )

    if diff.replay_valid:
        base = max(1, diff.est_tokens_replay)
        sq_pct = round((1.0 - diff.est_tokens_squash / base) * 100.0, 1) if diff.est_tokens_replay else 0.0
        pr_pct = round((1.0 - diff.est_tokens_pruned / base) * 100.0, 1) if diff.est_tokens_replay else 0.0
        lines.append(
            f"Budgets: squash ~{diff.est_tokens_squash:,} tok ({sq_pct:+.1f}% saved) | "
            f"pruned ~{diff.est_tokens_pruned:,} tok ({pr_pct:+.1f}% saved) | "
            f"replay ~{diff.est_tokens_replay:,} tok"
        )
    else:
        lines.append(
            f"Budgets: squash ~{diff.est_tokens_squash:,} tok | "
            f"pruned/replay invalid ({clean(diff.replay_error)})"
        )

    lines.append("Items (pass `--items <spec>` to cherry-pick):")
    max_preview = 20
    for idx, role, preview in diff.preview_items[:max_preview]:
        lines.append(f"  [{idx}] {clean(role):9s} {clean(preview)}")
    if len(diff.preview_items) > max_preview:
        lines.append(f"  ... (+{len(diff.preview_items) - max_preview} more item(s))")
    _append_git_section()
    return "\n".join(lines)


def run_export_command(runtime: SessionRuntime, rest: str) -> tuple[Path, str]:
    """Execute `/export [path.md] [--full]`, returning `(dest_path, mode_label)`."""
    if runtime.session is None:
        raise ValueError("(nothing to export yet — submit a prompt first)")
    parsed = parse_export_args(rest)
    dest = session_ops.resolve_export_path(runtime.session, parsed.explicit_path)
    md_text = session_ops.export_markdown(runtime.session, include_tools=parsed.include_tools)
    write_bytes_atomic(dest, md_text.encode("utf-8"))
    return dest, ("full" if parsed.include_tools else "prose")


def run_diff_command(
    runtime: SessionRuntime,
    rest: str,
    *,
    resolve_open_branch: Callable[[str], Session | None] | None = None,
) -> session_ops.BranchDiff:
    """Execute `/diff <branch_id> [--force]` without mutating either session or taking write locks."""
    if runtime.session is None:
        raise ValueError("(submit a prompt first before diffing a branch)")
    parsed = parse_diff_args(rest)
    branch_id = runtime.store.resolve(parsed.branch_query)
    if branch_id == runtime.session_id:
        raise ValueError("cannot diff a session against itself.")
    if resolve_open_branch is not None:
        open_sess = resolve_open_branch(branch_id)
        if open_sess is not None:
            return session_ops.diff_branch(runtime.session, open_sess, force=parsed.force)
    with runtime.store.open_readonly(branch_id) as branch_sess:
        return session_ops.diff_branch(runtime.session, branch_sess, force=parsed.force)


def run_merge_command(
    runtime: SessionRuntime,
    rest: str,
    *,
    resolve_open_branch: Callable[[str], Session | None] | None = None,
) -> session_ops.MergeResult | session_ops.MultiMergeResult:
    """Execute `/merge <branch_id...> [--mode squash|pruned|replay] ...` across REPL and ACP."""
    if runtime.session is None:
        raise ValueError("(submit a prompt first before merging a branch)")
    parsed = parse_merge_args(rest)
    queries = parsed.all_branch_queries
    branch_ids = [runtime.store.resolve(q) for q in queries]
    for bid in branch_ids:
        if bid == runtime.session_id:
            raise ValueError("cannot merge a session into itself.")

    def _open_branch(stack: contextlib.ExitStack, bid: str) -> Session:
        if resolve_open_branch is not None:
            open_sess = resolve_open_branch(bid)
            if open_sess is not None:
                return open_sess
        if parsed.dry_run:
            return stack.enter_context(runtime.store.open_readonly(bid))
        return stack.enter_context(runtime.store.open(bid))

    with contextlib.ExitStack() as stack:
        if len(branch_ids) == 1:
            branch_sess = _open_branch(stack, branch_ids[0])
            return session_ops.merge(
                runtime.session,
                branch_sess,
                mode=parsed.mode,
                summary=parsed.summary,
                items_spec=parsed.items_spec,
                force=parsed.force,
                dry_run=parsed.dry_run,
                git_action=parsed.git_action,
                cleanup_worktree=parsed.cleanup_worktree,
                force_cleanup=parsed.force_cleanup,
                delete_branch=parsed.delete_branch,
            )
        branches = [_open_branch(stack, bid) for bid in branch_ids]
        return session_ops.merge_many(
            runtime.session,
            branches,
            mode=parsed.mode,
            summary=parsed.summary,
            force=parsed.force,
            dry_run=parsed.dry_run,
        )


def format_merge_message(merged: session_ops.MergeResult | session_ops.MultiMergeResult) -> str:
    if isinstance(merged, session_ops.MultiMergeResult):
        prefix = "[dry-run] Would merge" if merged.dry_run else "Merged"
        parts = [f"{prefix} {len(merged.merged)} branch(es) ({merged.mode}, ~{merged.est_tokens_added:,} tok):"]
        for m in merged.merged:
            inc = ", incremental" if m.incremental else ""
            parts.append(f"  + {m.branch_session_id} ({m.merged_items} item(s) from fork@{m.fork_item_index}{inc})")
        for bid, reason in merged.skipped:
            parts.append(f"  - skipped {bid}: {reason}")
        return "\n".join(parts)

    extras: list[str] = []
    if merged.incremental:
        extras.append("incremental")
    if merged.pruned_tool_outputs:
        extras.append(f"pruned {merged.pruned_tool_outputs} tool output(s)")
    if merged.est_tokens_added:
        extras.append(f"~{merged.est_tokens_added:,} tok")
    extra_str = (", " + ", ".join(extras)) if extras else ""
    verb = "[dry-run] Would merge" if merged.dry_run else "Merged"
    msg = (
        f"{verb} {merged.branch_session_id} ({merged.mode}, {merged.merged_items} item(s) "
        f"from fork index {merged.fork_item_index}{extra_str})."
    )
    if merged.git_result is not None:
        msg += f"\nGit: {merged.git_result.summary}"
    if merged.worktree_cleanup is not None:
        cl = merged.worktree_cleanup
        cl_bits = []
        if cl.removed_worktree:
            cl_bits.append(f"removed worktree {cl.worktree_path}")
        if cl.deleted_branch:
            cl_bits.append(f"deleted branch {cl.git_branch}")
        if cl.note:
            cl_bits.append(cl.note)
        if cl_bits:
            msg += f"\nCleanup: {'; '.join(cl_bits)}"
    return msg


def format_merge_meta(merged: session_ops.MergeResult | session_ops.MultiMergeResult) -> dict[str, Any]:
    if isinstance(merged, session_ops.MultiMergeResult):
        return {
            "mergedBranchIds": [m.branch_session_id for m in merged.merged],
            "skippedBranches": [{"branchId": b, "reason": r} for b, r in merged.skipped],
            "mode": merged.mode,
            "dryRun": merged.dry_run,
            "estTokensAdded": merged.est_tokens_added,
        }
    out: dict[str, Any] = {
        "mergedBranchId": merged.branch_session_id,
        "mode": merged.mode,
        "dryRun": merged.dry_run,
        "mergedItems": merged.merged_items,
        "incremental": merged.incremental,
        "estTokensAdded": merged.est_tokens_added,
    }
    if merged.git_result is not None:
        out["gitAction"] = merged.git_result.action
        out["gitBranch"] = merged.git_result.git_branch
        out["gitSummary"] = merged.git_result.summary
    if merged.worktree_cleanup is not None:
        out["worktreeRemoved"] = merged.worktree_cleanup.removed_worktree
        out["gitBranchDeleted"] = merged.worktree_cleanup.deleted_branch
    return out


def _run_tree_command(runtime: SessionRuntime, rest: str, *, sanitize: bool) -> str:
    tokens = shlex.split(rest) if rest else []
    show_all = False
    limit = 200
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--all":
            show_all = True
            i += 1
        elif tok == "--limit":
            if i + 1 >= len(tokens):
                raise ValueError(_TREE_USAGE)
            try:
                limit = int(tokens[i + 1])
            except ValueError as exc:
                raise ValueError(_TREE_USAGE) from exc
            if limit < 1:
                raise ValueError(_TREE_USAGE)
            i += 2
        elif tok.startswith("--limit="):
            try:
                limit = int(tok.split("=", 1)[1])
            except ValueError as exc:
                raise ValueError(_TREE_USAGE) from exc
            if limit < 1:
                raise ValueError(_TREE_USAGE)
            i += 1
        else:
            raise ValueError(f"{_TREE_USAGE} (unknown argument {tok!r})")

    if show_all:
        if runtime.session is not None and runtime.session.store is not None:
            tree = runtime.session.store.session_tree(None, source=runtime.session.memory_source, limit=limit)
        else:
            from .memory.reader import MemoryReader

            if not runtime.db_path.is_file():
                return "(no saved sessions yet)"
            with MemoryReader(runtime.db_path) as reader:
                tree = reader.session_tree(None, source="btr", limit=limit)
        return format_session_tree(tree, current_session_id=runtime.session_id, sanitize=sanitize)

    if runtime.session is None:
        return "(session not materialized yet — submit a prompt first or run `/tree --all`)"
    tree = runtime.session_tree(limit=limit)
    return format_session_tree(tree, current_session_id=runtime.session_id, sanitize=sanitize)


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
    """Dispatch any of the shared slash commands (`/context`, `/rename`, `/model`, `/export`, `/merge`, `/diff`, `/tree`, `/rewind`, `/fork`)."""
    match cmd:
        case "/context":
            return SlashCommandResult(
                message=format_context_summary(runtime, show_thinking=show_thinking, sanitize=sanitize),
            )

        case "/rename":
            if not rest:
                return SlashCommandResult(message="Usage: /rename <new title>")
            try:
                new_title = runtime.rename(rest)
            except ValueError as exc:
                return SlashCommandResult(message=str(exc), is_error=True)
            return SlashCommandResult(message=f"Renamed session {runtime.session_id} -> {new_title!r}")

        case "/model":
            default_lbl = f"({runtime.provider.name} default)"
            if not rest:
                return SlashCommandResult(message=f"model: {runtime.model or default_lbl}")
            new_m = runtime.set_model(rest)
            return SlashCommandResult(message=f"Switched model to: {new_m or default_lbl}")

        case "/export":
            if runtime.session is None:
                return SlashCommandResult(message="(nothing to export yet — submit a prompt first)")
            try:
                dest, mode_lbl = run_export_command(runtime, rest)
            except ValueError as exc:
                msg = str(exc)
                return SlashCommandResult(message=msg, is_error=not msg.startswith("Usage:"))
            except OSError as exc:
                return SlashCommandResult(message=f"failed to export session: {exc}", is_error=True)
            return SlashCommandResult(
                message=f"Exported ({mode_lbl}) to {dest}",
                meta={"exportPath": str(dest)},
            )

        case "/diff":
            if runtime.session is None:
                return SlashCommandResult(message="(submit a prompt first before diffing a branch)")
            try:
                diff = run_diff_command(runtime, rest, resolve_open_branch=resolve_open_branch)
            except (
                FileNotFoundError,
                InvalidSessionIdError,
                SessionBusy,
                TranscriptValidationError,
                ValueError,
                OSError,
            ) as exc:
                msg = str(exc)
                return SlashCommandResult(message=msg, is_error=not msg.startswith("Usage:"))
            return SlashCommandResult(
                message=format_branch_diff(diff, sanitize=sanitize),
                meta={
                    "branchId": diff.branch_session_id,
                    "pendingItems": diff.pending_items,
                    "estTokensSquash": diff.est_tokens_squash,
                    "estTokensPruned": diff.est_tokens_pruned,
                    "estTokensReplay": diff.est_tokens_replay,
                },
            )

        case "/tree":
            try:
                rendered = _run_tree_command(runtime, rest, sanitize=sanitize)
            except (ValueError, OSError) as exc:
                msg = str(exc)
                return SlashCommandResult(message=msg, is_error=not msg.startswith("Usage:"))
            return SlashCommandResult(message=rendered)

        case "/merge":
            if runtime.session is None:
                return SlashCommandResult(message="(submit a prompt first before merging a branch)")
            try:
                merged = run_merge_command(runtime, rest, resolve_open_branch=resolve_open_branch)
            except (
                FileNotFoundError,
                InvalidSessionIdError,
                SessionBusy,
                TranscriptValidationError,
                WorktreeError,
                ValueError,
                OSError,
            ) as exc:
                msg = str(exc)
                return SlashCommandResult(message=msg, is_error=not msg.startswith("Usage:"))
            return SlashCommandResult(
                message=format_merge_message(merged),
                meta=format_merge_meta(merged),
            )

        case "/rewind":
            if runtime.session is None:
                return SlashCommandResult(message="(no user turns in transcript to rewind)")
            turns = runtime.session.list_user_turns()
            if not turns:
                return SlashCommandResult(message="(no user turns in transcript to rewind)")
            choice_num: int | None = None
            if rest:
                try:
                    choice_num = int(rest)
                except ValueError:
                    return SlashCommandResult(message="Usage: /rewind [turn_number]")
            elif choose_rewind_turn is not None:
                choice_num = choose_rewind_turn(turns)
                if choice_num is None:
                    return SlashCommandResult(message="")
            else:
                listing = "\n".join(f"{n}. {prev[:80]}" for n, prev in turns)
                return SlashCommandResult(message=f"Usage: /rewind <turn_number>\n\n{listing}")
            try:
                rw = session_ops.rewind(runtime.session, choice_num)
            except ValueError as exc:
                return SlashCommandResult(message=str(exc), is_error=True)
            return SlashCommandResult(
                message=(
                    f"Rewound before prompt #{rw.turn_number} "
                    f"(removed {rw.removed_items} items, {rw.remaining_items} remaining; "
                    "history preserved in memory.db)."
                ),
                rewound_prompt=rw.rewound_prompt,
            )

        case "/fork":
            old_id = runtime.session_id
            try:
                f_args = parse_fork_args(rest)
                forked = runtime.spawn_fork(
                    title=f_args.title,
                    preserve_cache=f_args.preserve_cache,
                    worktree=f_args.worktree,
                    worktree_branch=f_args.worktree_branch,
                    copy_dirty=f_args.copy_dirty,
                )
            except (ValueError, OSError, ShellNotFoundError, WorktreeError) as exc:
                msg = str(exc)
                return SlashCommandResult(message=msg, is_error=not msg.startswith("Usage:"))
            cache_note = (
                "cache-shared"
                if (f_args.preserve_cache and forked.session is not None and forked.session.meta.cache_origin_session_id)
                else "fresh-cache"
            )
            wt_branch = forked.session.meta.git_branch if forked.session is not None else ""
            wt_path = forked.session.meta.worktree_path if forked.session is not None else ""
            wt_suffix = f", worktree: {wt_branch} @ {wt_path}" if wt_branch else ""
            meta_out: dict[str, Any] = {
                "forkedSessionId": forked.session_id,
                "cacheShared": cache_note == "cache-shared",
            }
            if wt_branch:
                meta_out["gitBranch"] = wt_branch
            if wt_path:
                meta_out["worktreePath"] = wt_path
            return SlashCommandResult(
                message=f"Forked {old_id} -> {forked.session_id} (title: {forked.title!r}, {cache_note}{wt_suffix}).",
                new_runtime=forked,
                old_session_id=old_id,
                meta=meta_out,
                update_meta={"btr_forked_session_id": forked.session_id, "btr_parent_session_id": old_id},
            )

        case _:
            return SlashCommandResult(handled=False)
