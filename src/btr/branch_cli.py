"""CLI subcommands for Git-grade session branching: `btr fork`, `btr fanout`, `btr diff`, `btr merge`, `btr tree`."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

from . import session_ops
from .commands import format_branch_diff, format_merge_message
from .config import btr_home, ensure_home, memory_db_path
from .events import HarnessEvent, ModelCallEvent, ToolEndEvent, ToolStartEvent
from .fanout import (
    FanoutStrategy,
    ForkRunSpec,
    RecursionDepthError,
    StandaloneGitIntegration,
    auto_merge_branches,
    fanout_forks,
    format_fanout_summary,
    integrate_branch_git_only,
    run_fork_headless,
)
from .memory import MemoryReader, format_session_tree
from .readonly_shell import READONLY_SANDBOX_MODES, ReadOnlySandboxUnavailableError
from .registry import registered_providers
from .session import InvalidSessionIdError, Session, SessionBusy, SessionStore
from .shell import ShellNotFoundError
from .transcript import TranscriptValidationError
from .worktree import (
    GitIntegrateAction,
    WorktreeError,
    generate_git_patch,
    inspect_git_branch,
    remove_git_worktree,
)

__all__ = [
    "cmd_diff",
    "cmd_fanout",
    "cmd_fork",
    "cmd_merge",
    "cmd_tree",
    "cmd_worktree",
]


def _resolve_source_session_id(store: SessionStore, explicit: str | None) -> str:
    if explicit:
        return store.resolve(explicit)
    env_sid = (os.environ.get("BTR_SESSION_ID") or "").strip()
    if env_sid:
        return store.resolve(env_sid)
    latest = store.find_latest_for_cwd(Path.cwd())
    if latest:
        return latest
    raise FileNotFoundError(
        "no session specified and no active ($BTR_SESSION_ID) or recent session found for current directory"
    )


def _dump_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def _read_prompt_arg(raw: str) -> str:
    text = sys.stdin.read() if raw == "-" else raw
    if not text.strip():
        raise ValueError("prompt cannot be empty")
    return text


def _serialize_merge_outcome(
    target_id: str,
    result: session_ops.MergeResult | session_ops.MultiMergeResult,
) -> dict[str, Any]:
    if isinstance(result, session_ops.MultiMergeResult):
        return {
            "target_session_id": target_id,
            "mode": result.mode,
            "dry_run": result.dry_run,
            "est_tokens_added": result.est_tokens_added,
            "merged": [dataclasses.asdict(m) for m in result.merged],
            "skipped": [{"branch_session_id": b, "reason": r} for b, r in result.skipped],
        }
    return {"target_session_id": target_id, **dataclasses.asdict(result)}


def _make_progress_printer(prefix: str) -> Any:
    def _on_event(ev: HarnessEvent) -> None:
        if isinstance(ev, ModelCallEvent):
            print(f"{prefix}turn {ev.turn}: thinking...", file=sys.stderr, flush=True)
        elif isinstance(ev, ToolStartEvent):
            desc = ev.call.description or ev.call.command[:60]
            print(f"{prefix}tool: {desc}", file=sys.stderr, flush=True)
        elif isinstance(ev, ToolEndEvent):
            print(f"{prefix}tool exit={ev.exit_code} ({ev.duration_s:.1f}s)", file=sys.stderr, flush=True)

    return _on_event


def cmd_fork(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr fork [session_id] [--title TITLE] [--no-cache] [--run PROMPT] [--readonly] [--merge [MODE]] ...`."""
    provider_choices = ("auto", *registered_providers())
    p = argparse.ArgumentParser(
        prog="btr fork",
        description=(
            "Fork a btr session into a new independent branch (prefix-cache-preserving by default).\n"
            "Pass `--run PROMPT` (or `-p PROMPT`) to execute headlessly right away, optionally under `--readonly` OS sandboxing."
        ),
    )
    p.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="Parent session ID or prefix (default: $BTR_SESSION_ID or latest session in cwd)",
    )
    p.add_argument("--title", default=None, help="Title for the new forked branch")
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Start the branch with a fresh prompt cache header instead of sharing the parent's KV prefix",
    )
    p.add_argument("--workdir", default=None, help="Optional override working directory for the forked branch")
    p.add_argument(
        "-w",
        "--worktree",
        action="store_true",
        help="Create an isolated git worktree + dedicated branch for this fork (preserves parent KV prefix cache)",
    )
    p.add_argument("--worktree-branch", default=None, help="Explicit git branch name for --worktree")
    p.add_argument("--worktree-path", default=None, help="Explicit destination directory for --worktree")
    p.add_argument(
        "--copy-dirty",
        action="store_true",
        help="With --worktree, copy uncommitted tracked & untracked parent edits into the new worktree",
    )
    p.add_argument(
        "--run",
        "-p",
        dest="run_prompt",
        default=None,
        help="Immediately run a headless prompt in the newly forked branch (use '-' to read from stdin)",
    )
    p.add_argument(
        "--readonly",
        action="store_true",
        help="In --run mode, execute shell commands inside an OS read-only sandbox (seatbelt/bwrap)",
    )
    p.add_argument(
        "--sandbox",
        choices=READONLY_SANDBOX_MODES,
        default="auto",
        help="OS sandbox backend for --readonly (default: auto)",
    )
    p.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow outbound shell network inside --readonly sandbox (blocked by default)",
    )
    p.add_argument("--provider", choices=provider_choices, default=None, help="Override provider for --run branch")
    p.add_argument("--model", default=None, help="Override model slug for --run branch")
    p.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Override reasoning effort for --run branch",
    )
    p.add_argument("--max-turns", type=int, default=None, help="Max loop turns for --run branch")
    p.add_argument("--timeout", type=float, default=None, help="Wall-clock timeout in seconds for --run branch")
    p.add_argument("--max-depth", type=int, default=None, help="Override BTR_MAX_DEPTH recursion limit")
    p.add_argument(
        "--merge",
        nargs="?",
        const="squash",
        default=None,
        choices=("squash", "pruned", "replay"),
        help="After --run succeeds, auto-merge branch back into parent (default mode: squash)",
    )
    p.add_argument("--merge-summary", default=None, help="Optional explicit summary note when used with --merge")
    p.add_argument("--verify", default=None, help="Shell verification command to run in branch workdir after --run completes")
    p.add_argument("--verify-timeout", type=float, default=120.0, help="Timeout in seconds for --verify command (default: 120)")
    p.add_argument("--git-apply", action="store_true", help="With --run and --worktree, apply branch git diff to parent (works lock-free without --merge)")
    p.add_argument("--git-merge", action="store_true", help="With --run and --worktree, git-merge branch commits into parent (works lock-free without --merge)")
    p.add_argument("--cleanup-worktree", action="store_true", help="With --merge or --git-apply/--git-merge, remove the branch worktree after integrating")
    p.add_argument("--delete-branch", action="store_true", help="With --cleanup-worktree, also delete the branch's git ref")
    p.add_argument("--quiet", action="store_true", help="Suppress stderr progress diagnostics in --run mode")
    p.add_argument("--json", action="store_true", help="Emit JSON result envelope on stdout")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    if args.merge is not None and args.run_prompt is None:
        print("btr fork: --merge requires --run / -p", file=sys.stderr)
        return 1
    if args.readonly and args.run_prompt is None:
        print("btr fork: --readonly requires --run / -p", file=sys.stderr)
        return 1
    if args.verify and args.run_prompt is None:
        print("btr fork: --verify requires --run / -p", file=sys.stderr)
        return 1
    if args.git_apply and args.git_merge:
        print("btr fork: --git-apply and --git-merge are mutually exclusive", file=sys.stderr)
        return 1
    fork_git_action: GitIntegrateAction | None = "apply" if args.git_apply else ("merge" if args.git_merge else None)
    if (fork_git_action or args.cleanup_worktree) and args.run_prompt is None:
        print("btr fork: --git-apply / --git-merge / --cleanup-worktree require --run / -p", file=sys.stderr)
        return 1
    if args.cleanup_worktree and args.merge is None and fork_git_action is None:
        print("btr fork: --cleanup-worktree requires --merge or --git-apply/--git-merge", file=sys.stderr)
        return 1
    use_worktree = bool(args.worktree or args.worktree_branch or args.worktree_path or args.copy_dirty)

    try:
        home = ensure_home(Path(args.home) if args.home else None)
        store = SessionStore(home)
        parent_id = _resolve_source_session_id(store, args.session_id)

        if args.run_prompt is None:
            with store.open_readonly(parent_id) as parent_sess, session_ops.fork(
                store,
                parent_sess,
                title=args.title,
                preserve_cache=not args.no_cache,
                workdir=args.workdir,
                worktree=use_worktree,
                worktree_branch=args.worktree_branch,
                worktree_path=args.worktree_path,
                copy_dirty=args.copy_dirty,
            ) as forked:
                payload: dict[str, Any] = {
                    "session_id": forked.session_id,
                    "parent_id": forked.meta.parent_id,
                    "title": forked.meta.title,
                    "fork_item_index": forked.meta.fork_item_index,
                    "cache_shared": bool(forked.meta.cache_origin_session_id),
                    "cache_origin_session_id": forked.meta.cache_origin_session_id,
                    "workdir": str(forked.workdir),
                    "transcript_path": str(forked.transcript.path),
                }
                if forked.meta.worktree_path:
                    payload["worktree_path"] = forked.meta.worktree_path
                if forked.meta.git_branch:
                    payload["git_branch"] = forked.meta.git_branch
                if forked.meta.git_base_commit:
                    payload["git_base_commit"] = forked.meta.git_base_commit
            if args.json:
                print(_dump_json(payload))
            else:
                cache_lbl = "cache-shared" if payload["cache_shared"] else "fresh-cache"
                wt_lbl = f", wt:{payload['git_branch']}" if payload.get("git_branch") else ""
                print(
                    f"Forked {payload['parent_id']} -> {payload['session_id']} "
                    f"({payload['title']!r}, fork@{payload['fork_item_index']}, {cache_lbl}{wt_lbl})"
                )
                if payload.get("worktree_path"):
                    print(f"  worktree: {payload['worktree_path']} (branch {payload.get('git_branch', '')})")
                print(f"  resume:   btr --session {payload['session_id']}")
                print(f"  diff:     btr diff {payload['session_id']}")
            return 0

        prompt_text = _read_prompt_arg(args.run_prompt)
        spec = ForkRunSpec(
            prompt=prompt_text,
            title=args.title,
            model=args.model,
            provider=args.provider,
            reasoning_effort=args.reasoning_effort,
            max_turns=args.max_turns,
            preserve_cache=not args.no_cache,
            workdir=args.workdir,
            worktree=use_worktree,
            worktree_branch=args.worktree_branch,
            worktree_path=args.worktree_path,
            copy_dirty=args.copy_dirty,
            readonly=args.readonly,
            sandbox=args.sandbox,
            allow_network=args.allow_network,
            timeout_s=args.timeout,
            verify_cmd=args.verify,
            verify_timeout_s=args.verify_timeout,
        )
        on_ev = None if args.quiet else _make_progress_printer("[fork] ")
        result = asyncio.run(
            run_fork_headless(
                store,
                parent_id,
                spec,
                max_depth=args.max_depth,
                on_event=on_ev,
            )
        )
        merge_res: session_ops.MergeResult | session_ops.MultiMergeResult | None = None
        merge_skipped = ""
        git_integration: StandaloneGitIntegration | None = None
        git_skipped = ""
        if args.merge is not None:
            if result.status == "done":
                merge_res, merge_skipped = auto_merge_branches(
                    store,
                    result.parent_id,
                    [result.session_id],
                    merge_mode=args.merge,
                    summary=args.merge_summary,
                    git_action=fork_git_action,
                    cleanup_worktree=args.cleanup_worktree,
                    force_cleanup=bool(fork_git_action == "apply"),
                    delete_branch=args.delete_branch,
                )
            else:
                merge_skipped = f"branch finished with status={result.status!r}"
        elif fork_git_action is not None:
            if result.status == "done":
                git_integration, git_skipped = integrate_branch_git_only(
                    store,
                    result.parent_id,
                    [result.session_id],
                    git_action=fork_git_action,
                    cleanup_worktree=args.cleanup_worktree,
                    force_cleanup=bool(fork_git_action == "apply"),
                    delete_branch=args.delete_branch,
                )
            else:
                git_skipped = f"branch finished with status={result.status!r}"
    except (
        FileNotFoundError,
        InvalidSessionIdError,
        ReadOnlySandboxUnavailableError,
        RecursionDepthError,
        SessionBusy,
        ShellNotFoundError,
        TranscriptValidationError,
        WorktreeError,
        UnicodeDecodeError,
        ValueError,
        OSError,
    ) as exc:
        print(f"btr fork: {exc}", file=sys.stderr)
        return 1

    if args.json:
        out = result.to_dict()
        if args.merge is not None:
            out["merge_mode"] = args.merge
            if merge_res is not None:
                out["merge"] = _serialize_merge_outcome(result.parent_id, merge_res)
            if merge_skipped:
                out["merge_skipped_reason"] = merge_skipped
        if git_integration is not None:
            out["git_integration"] = git_integration.to_dict()
        if git_skipped:
            out["git_skipped_reason"] = git_skipped
        print(_dump_json(out))
    else:
        if result.response:
            print(result.response)
        elif result.error:
            print(f"btr fork: {result.error}", file=sys.stderr)
        if not args.quiet:
            flags = ["cache" if result.cache_shared else "fresh"]
            if result.readonly:
                flags.append("ro")
            if result.git_branch:
                flags.append(f"wt:{result.git_branch}")
            if result.verify_passed is True:
                flags.append(f"verify=ok {result.verify_duration_s:.1f}s")
            elif result.verify_passed is False:
                flags.append(f"verify=exit {result.verify_exit}")
            print(
                f"[fork {result.session_id}] status={result.status} turns={result.turns} "
                f"tools={result.tool_calls} dur={result.duration_s:.1f}s ({', '.join(flags)})",
                file=sys.stderr,
            )
            if merge_res is not None:
                print(format_merge_message(merge_res), file=sys.stderr)
            elif merge_skipped:
                print(f"[fork] auto-merge skipped: {merge_skipped}", file=sys.stderr)
            if git_integration is not None:
                print(
                    f"[fork] git-{git_integration.git_result.action}: {git_integration.git_result.summary}",
                    file=sys.stderr,
                )
            elif git_skipped:
                print(f"[fork] git integration skipped: {git_skipped}", file=sys.stderr)
    return 0 if result.status == "done" else 1


def _load_prompts_file(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"prompts file {path} is empty")
    if stripped.startswith("["):
        data = json.loads(stripped)
        if not isinstance(data, list) or not data:
            raise ValueError(f"prompts file {path} JSON must be a non-empty list")
        entries: list[dict[str, Any]] = []
        for idx, item in enumerate(data):
            if isinstance(item, str) and item.strip():
                entries.append({"prompt": item.strip()})
            elif isinstance(item, dict) and isinstance(item.get("prompt"), str) and item["prompt"].strip():
                entries.append(dict(item))
            else:
                raise ValueError(f"prompts file {path} item #{idx} must be a non-empty string or object with 'prompt'")
        return entries
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError(f"prompts file {path} contains no non-comment prompt lines")
    return [{"prompt": ln} for ln in lines]


def cmd_fanout(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr fanout [session_id] -p PROMPT [-p PROMPT ...] [--models m1,m2] [--race] [--readonly] [--merge [MODE]]`."""
    provider_choices = ("auto", *registered_providers())
    p = argparse.ArgumentParser(
        prog="btr fanout",
        description=(
            "Spawn N prefix-cache-preserving forked branches in parallel (`all` or `--race` speculative execution), "
            "optionally under `--readonly` OS sandboxing and with automatic `--merge` fan-in."
        ),
    )
    p.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="Parent session ID or prefix (default: $BTR_SESSION_ID or latest session in cwd)",
    )
    p.add_argument(
        "-p",
        "--prompt",
        dest="prompts",
        action="append",
        default=[],
        help="Prompt for a branch (repeatable; or pass one prompt together with --models)",
    )
    p.add_argument(
        "--prompts-file",
        default=None,
        help="File containing branch specs (JSON array of strings/objects, or one prompt per line)",
    )
    p.add_argument(
        "--models",
        default=None,
        help="Comma-separated model slugs (expands a single -p across N models, or zips 1:1 with N prompts)",
    )
    p.add_argument(
        "--titles",
        default=None,
        help="Optional comma-separated titles for the spawned branches",
    )
    p.add_argument("--concurrency", type=int, default=4, help="Max concurrent branches (default: 4)")
    p.add_argument(
        "--race",
        action="store_true",
        help="Speculative race mode: cancel remaining sibling branches as soon as the first succeeds",
    )
    p.add_argument("--readonly", action="store_true", help="Run branches inside OS read-only sandbox (seatbelt/bwrap)")
    p.add_argument(
        "--sandbox",
        choices=READONLY_SANDBOX_MODES,
        default="auto",
        help="OS sandbox backend for --readonly (default: auto)",
    )
    p.add_argument("--allow-network", action="store_true", help="Allow outbound shell network inside --readonly")
    p.add_argument("--no-cache", action="store_true", help="Disable shared ancestor prompt KV-cache on branches")
    p.add_argument("--workdir", default=None, help="Optional override working directory for branches")
    p.add_argument(
        "-w",
        "--worktree",
        action="store_true",
        help="Give each parallel branch its own isolated git worktree + branch (shared parent KV cache)",
    )
    p.add_argument(
        "--copy-dirty",
        action="store_true",
        help="With --worktree, copy uncommitted parent edits into each branch worktree",
    )
    p.add_argument("--provider", choices=provider_choices, default=None, help="Default provider override for branches")
    p.add_argument("--model", default=None, help="Default model override for branches")
    p.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Default reasoning effort override for branches",
    )
    p.add_argument("--max-turns", type=int, default=None, help="Max loop turns per branch")
    p.add_argument("--timeout", type=float, default=None, help="Per-branch wall-clock timeout in seconds")
    p.add_argument("--max-depth", type=int, default=None, help="Override BTR_MAX_DEPTH recursion limit")
    p.add_argument(
        "--merge",
        nargs="?",
        const="squash",
        default=None,
        choices=("squash", "pruned", "replay"),
        help="Auto-merge succeeded branches (or race winner) back into parent (default mode: squash)",
    )
    p.add_argument("--merge-summary", default=None, help="Optional top-level summary note for --merge")
    p.add_argument(
        "--verify",
        default=None,
        help="Shell verification command run in each branch workdir (in --race, only exit-0 branches win!)",
    )
    p.add_argument("--verify-timeout", type=float, default=120.0, help="Timeout in seconds for --verify command (default: 120)")
    p.add_argument("--git-apply", action="store_true", help="With --worktree, apply winning branch git diff to parent (works lock-free without --merge)")
    p.add_argument("--git-merge", action="store_true", help="With --worktree, git-merge winning branch commits into parent (works lock-free without --merge)")
    p.add_argument("--cleanup-worktree", action="store_true", help="With --merge or --git-apply/--git-merge, remove winning branch worktree after integrating")
    p.add_argument("--cleanup-losers", action="store_true", help="Remove worktrees of failed/non-winning branches after fanout")
    p.add_argument("--delete-branch", action="store_true", help="With --cleanup-worktree / --cleanup-losers, also delete git branch refs")
    p.add_argument("--quiet", action="store_true", help="Suppress per-branch progress diagnostics on stderr")
    p.add_argument("--json", action="store_true", help="Emit JSON fan-out envelope on stdout")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    try:
        raw_entries: list[dict[str, Any]] = []
        for raw_p in args.prompts:
            raw_entries.append({"prompt": _read_prompt_arg(raw_p)})
        if args.prompts_file:
            raw_entries.extend(_load_prompts_file(Path(args.prompts_file).expanduser()))
        if not raw_entries:
            raise ValueError("provide at least one `-p PROMPT` or `--prompts-file PATH`")

        models_list = [m.strip() for m in (args.models or "").split(",") if m.strip()]
        if models_list:
            if len(raw_entries) == 1:
                base = raw_entries[0]
                raw_entries = [
                    {**base, "model": m, "title": base.get("title") or f"branch-{i + 1} ({m})"}
                    for i, m in enumerate(models_list)
                ]
            elif len(models_list) == len(raw_entries):
                raw_entries = [{**entry, "model": entry.get("model") or m} for entry, m in zip(raw_entries, models_list, strict=True)]
            else:
                raise ValueError(
                    f"--models count ({len(models_list)}) must be 1 prompt expanded across models or match prompt count ({len(raw_entries)})"
                )

        titles_list = [t.strip() for t in (args.titles or "").split(",") if t.strip()]
        specs: list[ForkRunSpec] = []
        for i, entry in enumerate(raw_entries):
            title = entry.get("title")
            if not title and i < len(titles_list):
                title = titles_list[i]
            if not title:
                title = f"fanout-{i + 1}"
            specs.append(
                ForkRunSpec(
                    prompt=str(entry["prompt"]),
                    title=str(title),
                    model=entry.get("model") if entry.get("model") is not None else args.model,
                    provider=entry.get("provider") if entry.get("provider") is not None else args.provider,
                    reasoning_effort=(
                        entry.get("reasoning_effort")
                        if entry.get("reasoning_effort") is not None
                        else args.reasoning_effort
                    ),
                    max_turns=entry.get("max_turns") if entry.get("max_turns") is not None else args.max_turns,
                    preserve_cache=(
                        bool(entry["preserve_cache"])
                        if "preserve_cache" in entry
                        else (not args.no_cache)
                    ),
                    workdir=entry.get("workdir") if entry.get("workdir") is not None else args.workdir,
                    worktree=(
                        bool(entry["worktree"])
                        if "worktree" in entry
                        else bool(args.worktree or args.copy_dirty)
                    ),
                    worktree_branch=entry.get("worktree_branch"),
                    worktree_path=entry.get("worktree_path"),
                    copy_dirty=(
                        bool(entry["copy_dirty"]) if "copy_dirty" in entry else bool(args.copy_dirty)
                    ),
                    readonly=bool(entry["readonly"]) if "readonly" in entry else args.readonly,
                    sandbox=str(entry.get("sandbox") or args.sandbox),
                    allow_network=(
                        bool(entry["allow_network"]) if "allow_network" in entry else args.allow_network
                    ),
                    timeout_s=entry.get("timeout_s") if entry.get("timeout_s") is not None else args.timeout,
                    verify_cmd=entry.get("verify_cmd") if entry.get("verify_cmd") is not None else args.verify,
                    verify_timeout_s=(
                        float(entry["verify_timeout_s"])
                        if entry.get("verify_timeout_s") is not None
                        else args.verify_timeout
                    ),
                )
            )

        if args.git_apply and args.git_merge:
            raise ValueError("--git-apply and --git-merge are mutually exclusive")
        fo_git_action: GitIntegrateAction | None = (
            "apply" if args.git_apply else ("merge" if args.git_merge else None)
        )
        if args.cleanup_worktree and args.merge is None and fo_git_action is None:
            raise ValueError("--cleanup-worktree requires --merge or --git-apply/--git-merge")

        home = ensure_home(args.home)
        store = SessionStore(home)
        parent_id = _resolve_source_session_id(store, args.session_id)
        strategy: FanoutStrategy = "race" if args.race else "all"

        def _on_branch_event(idx: int, sid: str, ev: HarnessEvent) -> None:
            if args.quiet:
                return
            tag = f"[#{idx + 1} {sid[:12]}]" if sid else f"[#{idx + 1}]"
            if isinstance(ev, ModelCallEvent):
                print(f"{tag} turn {ev.turn}: thinking...", file=sys.stderr, flush=True)
            elif isinstance(ev, ToolStartEvent):
                desc = ev.call.description or ev.call.command[:50]
                print(f"{tag} tool: {desc}", file=sys.stderr, flush=True)

        fanout_res = asyncio.run(
            fanout_forks(
                store,
                parent_id,
                specs,
                strategy=strategy,
                concurrency=args.concurrency,
                max_depth=args.max_depth,
                merge_mode=args.merge,
                merge_summary=args.merge_summary,
                git_action=fo_git_action,
                cleanup_worktree=args.cleanup_worktree,
                cleanup_losers=args.cleanup_losers,
                force_cleanup=bool(fo_git_action == "apply"),
                delete_branch=args.delete_branch,
                on_branch_event=None if args.quiet else _on_branch_event,
            )
        )
    except (
        FileNotFoundError,
        InvalidSessionIdError,
        ReadOnlySandboxUnavailableError,
        RecursionDepthError,
        SessionBusy,
        ShellNotFoundError,
        TranscriptValidationError,
        WorktreeError,
        UnicodeDecodeError,
        ValueError,
        OSError,
    ) as exc:
        print(f"btr fanout: {exc}", file=sys.stderr)
        return 1

    if args.json:
        payload: dict[str, Any] = {
            "parent_id": fanout_res.parent_id,
            "strategy": fanout_res.strategy,
            "winner_session_id": fanout_res.winner_session_id,
            "duration_s": round(fanout_res.duration_s, 3),
            "results": [r.to_dict() for r in fanout_res.results],
        }
        if fanout_res.merged_mode:
            payload["merge_mode"] = fanout_res.merged_mode
        if fanout_res.merge_result is not None:
            payload["merge"] = _serialize_merge_outcome(fanout_res.parent_id, fanout_res.merge_result)
        if fanout_res.merge_skipped_reason:
            payload["merge_skipped_reason"] = fanout_res.merge_skipped_reason
        if fanout_res.git_integration is not None:
            payload["git_integration"] = fanout_res.git_integration.to_dict()
        if fanout_res.git_skipped_reason:
            payload["git_skipped_reason"] = fanout_res.git_skipped_reason
        if fanout_res.cleaned_worktrees:
            payload["cleaned_worktrees"] = list(fanout_res.cleaned_worktrees)
        print(_dump_json(payload))
    else:
        print(format_fanout_summary(fanout_res))

    any_ok = any(r.status == "done" for r in fanout_res.results)
    return 0 if any_ok else 1


def cmd_diff(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr diff <branch_id> [--into TARGET]` or `btr diff <target_id> <branch_id>`."""
    p = argparse.ArgumentParser(
        prog="btr diff",
        description=(
            "Inspect a forked branch's divergence, item indices, and token budgets across "
            "squash / pruned / replay without mutating either session."
        ),
    )
    p.add_argument("first", help="Branch session ID (or target session ID when 2 positional IDs are given)")
    p.add_argument("second", nargs="?", default=None, help="Optional branch session ID when first is the target")
    p.add_argument("--into", dest="target", default=None, help="Explicit target session ID (default: branch's parent)")
    p.add_argument("--force", action="store_true", help="Inspect full post-fork divergence even if already merged")
    p.add_argument(
        "--patch",
        action="store_true",
        help="Emit the full unified git diff of the branch's worktree against its base commit",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON diff object on stdout")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    try:
        home = btr_home(Path(args.home) if args.home else None)
        store = SessionStore(home, readonly=True)
        patch_text = ""
        if args.second is not None:
            if args.target is not None:
                raise ValueError("cannot specify both two positional session IDs and --into")
            target_id = store.resolve(args.first)
            branch_id = store.resolve(args.second)
            with store.open_readonly(target_id) as target_sess, store.open_readonly(branch_id) as branch_sess:
                diff = session_ops.diff_branch(target_sess, branch_sess, force=args.force)
                if args.patch:
                    if not (branch_sess.meta.worktree_path or branch_sess.meta.git_branch):
                        raise WorktreeError(f"branch {branch_id!r} has no associated git worktree")
                    patch_text = generate_git_patch(
                        branch_sess.meta.worktree_path,
                        base_commit=branch_sess.meta.git_base_commit,
                        git_branch=branch_sess.meta.git_branch,
                        repo_root=branch_sess.meta.worktree_repo_root,
                    ).decode("utf-8", errors="replace")
        else:
            branch_id = store.resolve(args.first)
            with store.open_readonly(branch_id) as branch_sess:
                if args.target:
                    target_id = store.resolve(args.target)
                elif branch_sess.meta.parent_id:
                    target_id = store.resolve(branch_sess.meta.parent_id)
                else:
                    env_sid = (os.environ.get("BTR_SESSION_ID") or "").strip()
                    if not env_sid:
                        raise ValueError(
                            f"branch {branch_id!r} has no parent_id; specify --into <target_id> or pass `<target> <branch>`"
                        )
                    target_id = store.resolve(env_sid)
                with store.open_readonly(target_id) as target_sess:
                    diff = session_ops.diff_branch(target_sess, branch_sess, force=args.force)
                if args.patch:
                    if not (branch_sess.meta.worktree_path or branch_sess.meta.git_branch):
                        raise WorktreeError(f"branch {branch_id!r} has no associated git worktree")
                    patch_text = generate_git_patch(
                        branch_sess.meta.worktree_path,
                        base_commit=branch_sess.meta.git_base_commit,
                        git_branch=branch_sess.meta.git_branch,
                        repo_root=branch_sess.meta.worktree_repo_root,
                    ).decode("utf-8", errors="replace")
    except (
        FileNotFoundError,
        InvalidSessionIdError,
        TranscriptValidationError,
        WorktreeError,
        ValueError,
        OSError,
    ) as exc:
        print(f"btr diff: {exc}", file=sys.stderr)
        return 1

    if args.json:
        data = dataclasses.asdict(diff)
        data["preview_items"] = [
            {"index": idx, "role": role, "preview": prev} for idx, role, prev in diff.preview_items
        ]
        if args.patch:
            data["git_patch"] = patch_text
        print(_dump_json(data))
    elif args.patch:
        sys.stdout.write(patch_text)
    else:
        print(format_branch_diff(diff, sanitize=True))
    return 0


def cmd_merge(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr merge <branch_id...> [--into TARGET] [--mode squash|pruned|replay] ...`."""
    p = argparse.ArgumentParser(
        prog="btr merge",
        description="Fold one or more forked branches into a target session (append-only, incremental).",
    )
    p.add_argument("branches", nargs="+", help="One or more branch session IDs or prefixes to merge")
    p.add_argument(
        "--into",
        dest="target",
        default=None,
        help="Target session ID (default: common parent_id of branch(es), or $BTR_SESSION_ID)",
    )
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument("--mode", choices=("squash", "pruned", "replay"), default=None, help="Merge mode")
    mode_group.add_argument("--squash", action="store_true", help="Compact branch into a single summary note (default)")
    mode_group.add_argument(
        "--pruned",
        action="store_true",
        help="Keep reasoning & tool calls verbatim while compacting bulky tool outputs",
    )
    mode_group.add_argument("--replay", action="store_true", help="Replay full post-fork divergence items")
    p.add_argument("--summary", default=None, help="Explicit summary text (squash or header note)")
    p.add_argument("--items", dest="items_spec", default=None, help="Cherry-pick divergence indices (e.g. 0:3,5)")
    git_group = p.add_mutually_exclusive_group()
    git_group.add_argument(
        "--git-apply",
        action="store_true",
        help="Validate and apply the branch worktree's full git diff into the target repo working tree",
    )
    git_group.add_argument(
        "--git-merge",
        action="store_true",
        help="Safely `git merge --no-edit` the branch's committed git branch into the target repo (aborts on conflict)",
    )
    p.add_argument(
        "--cleanup-worktree",
        action="store_true",
        help="Remove the branch's git worktree after a successful merge",
    )
    p.add_argument(
        "--force-cleanup",
        action="store_true",
        help="Force worktree/branch removal with --cleanup-worktree even if dirty/unmerged",
    )
    p.add_argument(
        "--delete-branch",
        action="store_true",
        help="Also delete the git branch when removing the worktree (implies --cleanup-worktree)",
    )
    p.add_argument(
        "--git-only",
        action="store_true",
        help="Integrate only the branch worktree's git diff/commits without modifying target transcript (lock-free)",
    )
    p.add_argument("--force", action="store_true", help="Re-merge full divergence ignoring prior merge cursor")
    p.add_argument("--dry-run", action="store_true", help="Preview merge impact without mutating the target session")
    p.add_argument("--json", action="store_true", help="Emit JSON result envelope on stdout")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    mode: session_ops.MergeMode = "squash"
    if args.mode is not None:
        mode = args.mode
    elif args.replay:
        mode = "replay"
    elif args.pruned:
        mode = "pruned"

    git_action: GitIntegrateAction = "apply" if args.git_apply else ("merge" if args.git_merge else "none")
    cleanup_wt = bool(args.cleanup_worktree or args.force_cleanup or args.delete_branch)
    if len(args.branches) > 1 and args.items_spec is not None:
        print("btr merge: --items can only be used when merging a single branch", file=sys.stderr)
        return 1
    if len(args.branches) > 1 and (git_action != "none" or cleanup_wt or args.git_only):
        print(
            "btr merge: --git-apply/--git-merge/--cleanup-worktree/--git-only can only be used with a single branch",
            file=sys.stderr,
        )
        return 1
    if args.git_only and git_action == "none":
        print("btr merge: --git-only requires --git-apply or --git-merge", file=sys.stderr)
        return 1
    if args.git_only and (args.items_spec is not None or args.summary is not None):
        print("btr merge: --git-only cannot be combined with --items or --summary", file=sys.stderr)
        return 1

    try:
        home = ensure_home(args.home)
        store = SessionStore(home)
        branch_ids = [store.resolve(q) for q in args.branches]

        # Determine target session ID.
        if args.target:
            target_id = store.resolve(args.target)
        else:
            parents: set[str] = set()
            for bid in branch_ids:
                with store.open_readonly(bid) as bs:
                    if bs.meta.parent_id:
                        parents.add(bs.meta.parent_id)
            if len(parents) == 1:
                target_id = store.resolve(next(iter(parents)))
            else:
                env_sid = (os.environ.get("BTR_SESSION_ID") or "").strip()
                if env_sid:
                    target_id = store.resolve(env_sid)
                else:
                    raise ValueError(
                        "could not infer target session (branches have no single common parent_id); pass --into <target_id>"
                    )

        for bid in branch_ids:
            if bid == target_id:
                raise ValueError("cannot merge a session into itself")

        if args.git_only:
            git_only_res, git_only_err = integrate_branch_git_only(
                store,
                target_id,
                [branch_ids[0]],
                git_action=git_action,
                cleanup_worktree=cleanup_wt,
                force_cleanup=bool(args.force_cleanup or git_action == "apply"),
                delete_branch=args.delete_branch,
                dry_run=args.dry_run,
            )
            if git_only_res is None:
                raise WorktreeError(git_only_err or "git-only integration failed")
            if args.json:
                print(_dump_json({"git_only": True, "git_integration": git_only_res.to_dict()}))
            else:
                prefix = "[dry-run] " if args.dry_run else ""
                print(
                    f"{prefix}Git-{git_only_res.git_result.action} {git_only_res.branch_session_id} "
                    f"-> {target_id}: {git_only_res.git_result.summary}"
                )
                if git_only_res.worktree_cleanup is not None and git_only_res.worktree_cleanup.removed_worktree:
                    print(f"Removed worktree: {git_only_res.worktree_cleanup.worktree_path}")
            return 0

        target_opener = store.open_readonly if args.dry_run else store.open
        with contextlib.ExitStack() as stack:
            target_sess: Session = stack.enter_context(target_opener(target_id))
            branch_sessions: list[Session] = [stack.enter_context(store.open_readonly(bid)) for bid in branch_ids]
            result: session_ops.MergeResult | session_ops.MultiMergeResult
            if len(branch_sessions) == 1:
                result = session_ops.merge(
                    target_sess,
                    branch_sessions[0],
                    mode=mode,
                    summary=args.summary,
                    items_spec=args.items_spec,
                    force=args.force,
                    dry_run=args.dry_run,
                    git_action=git_action,
                    cleanup_worktree=cleanup_wt,
                    force_cleanup=args.force_cleanup,
                    delete_branch=args.delete_branch,
                )
            else:
                result = session_ops.merge_many(
                    target_sess,
                    branch_sessions,
                    mode=mode,
                    summary=args.summary,
                    force=args.force,
                    dry_run=args.dry_run,
                )
    except (
        FileNotFoundError,
        InvalidSessionIdError,
        SessionBusy,
        TranscriptValidationError,
        WorktreeError,
        ValueError,
        OSError,
    ) as exc:
        print(f"btr merge: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(_dump_json(_serialize_merge_outcome(target_id, result)))
    else:
        print(format_merge_message(result))
    return 0


def cmd_tree(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr tree [session_id] [--limit N] [--home HOME] [--json]`."""
    p = argparse.ArgumentParser(
        prog="btr tree",
        description="Render the fork/merge lineage DAG of saved btr sessions read-only.",
    )
    p.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="Optional session ID or prefix to focus on its lineage component (default: show recent forest)",
    )
    p.add_argument("--limit", type=int, default=200, help="Maximum sessions to include (default: 200)")
    p.add_argument("--json", action="store_true", help="Emit JSON tree structure on stdout")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    if args.limit < 1:
        print("btr tree: --limit must be >= 1", file=sys.stderr)
        return 1

    try:
        home = btr_home(Path(args.home) if args.home else None)
        db_path = memory_db_path(home)
        if not db_path.is_file():
            if args.json:
                print(
                    _dump_json(
                        {
                            "focus_session_id": "",
                            "roots": [],
                            "nodes": {},
                            "children": {},
                            "total_nodes": 0,
                            "truncated": False,
                        }
                    )
                )
            else:
                print("(no sessions yet)")
            return 0

        focus_id: str | None = None
        if args.session_id:
            store = SessionStore(home, readonly=True)
            try:
                focus_id = store.resolve(args.session_id)
            except FileNotFoundError:
                focus_id = args.session_id.strip()

        with MemoryReader(db_path) as reader:
            tree = reader.session_tree(focus_id, source="btr", limit=args.limit)
    except (FileNotFoundError, InvalidSessionIdError, sqlite3.Error, ValueError, OSError) as exc:
        print(f"btr tree: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(_dump_json(tree))
    else:
        current_sid = focus_id or (os.environ.get("BTR_SESSION_ID") or "").strip() or None
        print(format_session_tree(tree, current_session_id=current_sid, sanitize=True))
    return 0


def _collect_worktree_entries(home: Path, store: SessionStore) -> list[dict[str, Any]]:
    """Collect all btr sessions that have an associated git worktree along with live git + merge status."""
    db_path = memory_db_path(home)
    merged_map: dict[str, list[dict[str, Any]]] = {}
    candidate_ids: list[str] = []
    if db_path.is_file():
        with MemoryReader(db_path) as reader:
            tree = reader.session_tree(None, source="btr", limit=500)
        for sid, node in tree.get("nodes", {}).items():
            if node.get("worktree_path") or node.get("git_branch"):
                candidate_ids.append(sid)
                merged_map[sid] = list(node.get("merged_into") or [])

    entries: list[dict[str, Any]] = []
    for sid in candidate_ids:
        try:
            with store.open_readonly(sid) as sess:
                meta = sess.meta
                if not (meta.worktree_path or meta.git_branch):
                    continue
                gd = inspect_git_branch(
                    meta.worktree_path,
                    base_commit=meta.git_base_commit,
                    git_branch=meta.git_branch,
                    repo_root=meta.worktree_repo_root,
                )
                entries.append(
                    {
                        "session_id": sid,
                        "parent_id": meta.parent_id,
                        "title": meta.title,
                        "worktree_path": meta.worktree_path,
                        "repo_root": meta.worktree_repo_root or gd.repo_root,
                        "git_branch": meta.git_branch or gd.git_branch,
                        "base_commit": meta.git_base_commit,
                        "worktree_exists": gd.worktree_exists,
                        "commits_ahead": gd.commits_ahead,
                        "dirty_files": gd.dirty_files,
                        "files_changed": len(gd.files_changed),
                        "insertions": gd.insertions,
                        "deletions": gd.deletions,
                        "merged_into": merged_map.get(sid, []),
                        "error": gd.error,
                    }
                )
        except (FileNotFoundError, InvalidSessionIdError, TranscriptValidationError, OSError):
            continue
    return entries


def cmd_worktree(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr worktree [list | remove <session_id> | prune]` — manage git worktrees coupled to forked sessions."""
    p = argparse.ArgumentParser(
        prog="btr worktree",
        description="List, remove, or safely prune git worktrees created by `btr fork --worktree` / `btr fanout --worktree`.",
    )
    sub = p.add_subparsers(dest="action")

    p_list = sub.add_parser("list", help="List sessions with associated git worktrees and their status")
    p_list.add_argument("--json", action="store_true", help="Emit JSON list on stdout")
    p_list.add_argument("--home", default=default_home, help="Override $BTR_HOME")

    p_rm = sub.add_parser("remove", help="Remove a specific session's git worktree")
    p_rm.add_argument("session_id", help="Session ID or prefix whose git worktree should be removed")
    p_rm.add_argument("--force", action="store_true", help="Force removal even if worktree has uncommitted edits")
    p_rm.add_argument("--delete-branch", action="store_true", help="Also delete the session's git branch")
    p_rm.add_argument("--json", action="store_true", help="Emit JSON result on stdout")
    p_rm.add_argument("--home", default=default_home, help="Override $BTR_HOME")

    p_prune = sub.add_parser("prune", help="Safely remove clean worktrees belonging to already-merged sessions")
    p_prune.add_argument(
        "--delete-branches",
        action="store_true",
        help="Also delete git branches safely via `git branch -d` (skips branches with unmerged commits)",
    )
    p_prune.add_argument("--dry-run", action="store_true", help="Report what would be pruned without removing anything")
    p_prune.add_argument("--json", action="store_true", help="Emit JSON summary on stdout")
    p_prune.add_argument("--home", default=default_home, help="Override $BTR_HOME")

    # Default `btr worktree` with no subcommand to `list`.
    if not argv or argv[0].startswith("-"):
        argv = ["list", *argv]
    args = p.parse_args(argv)

    try:
        raw_home = getattr(args, "home", None) or default_home
        is_ro = args.action == "list"
        home = btr_home(Path(raw_home) if raw_home else None) if is_ro else ensure_home(Path(raw_home) if raw_home else None)
        store = SessionStore(home, readonly=is_ro)

        if args.action == "list":
            entries = _collect_worktree_entries(home, store)
            if args.json:
                print(_dump_json(entries))
            elif not entries:
                print("(no worktree-backed sessions found)")
            else:
                for e in entries:
                    state = "active" if e["worktree_exists"] else "removed"
                    merged_lbl = "merged" if e["merged_into"] else "unmerged"
                    title_lbl = f" ({e['title']})" if e["title"] else ""
                    print(
                        f"{e['session_id']}{title_lbl}  [{state}, {merged_lbl}]  "
                        f"branch={e['git_branch']}  +{e['commits_ahead']}c {e['dirty_files']}d {e['files_changed']}f"
                    )
                    print(f"  path: {e['worktree_path']}")
            return 0

        if args.action == "remove":
            sid = store.resolve(args.session_id)
            with store.open_readonly(sid) as sess:
                if not sess.meta.worktree_path:
                    raise WorktreeError(f"session {sid!r} has no associated git worktree")
                wt_path = sess.meta.worktree_path
                repo_root = sess.meta.worktree_repo_root
                git_branch = sess.meta.git_branch
            res = remove_git_worktree(
                wt_path,
                repo_root=repo_root,
                git_branch=git_branch,
                force=args.force,
                delete_branch=args.delete_branch,
                home=home,
            )
            if args.json:
                print(_dump_json({"session_id": sid, **dataclasses.asdict(res)}))
            else:
                parts = []
                if res.removed_worktree:
                    parts.append(f"removed worktree {res.worktree_path}")
                if res.deleted_branch:
                    parts.append(f"deleted branch {res.git_branch}")
                if res.note:
                    parts.append(res.note)
                print(f"Session {sid}: " + ("; ".join(parts) or "no changes"))
            return 0

        if args.action == "prune":
            entries = _collect_worktree_entries(home, store)
            pruned: list[dict[str, Any]] = []
            skipped: list[dict[str, Any]] = []
            for e in entries:
                sid = e["session_id"]
                if not e["merged_into"]:
                    skipped.append({"session_id": sid, "reason": "session not merged"})
                    continue
                if e["worktree_exists"] and e["dirty_files"] > 0:
                    skipped.append({"session_id": sid, "reason": f"{e['dirty_files']} dirty file(s)"})
                    continue
                if not e["worktree_exists"] and not args.delete_branches:
                    continue
                if args.dry_run:
                    pruned.append(
                        {
                            "session_id": sid,
                            "worktree_path": e["worktree_path"],
                            "git_branch": e["git_branch"],
                            "dry_run": True,
                        }
                    )
                    continue
                try:
                    res = remove_git_worktree(
                        e["worktree_path"],
                        repo_root=e["repo_root"],
                        git_branch=e["git_branch"],
                        force=False,
                        delete_branch=args.delete_branches,
                        home=home,
                    )
                    pruned.append({"session_id": sid, **dataclasses.asdict(res)})
                except WorktreeError as exc:
                    skipped.append({"session_id": sid, "reason": str(exc)})

            if args.json:
                print(_dump_json({"dry_run": args.dry_run, "pruned": pruned, "skipped": skipped}))
            else:
                verb = "[dry-run] Would prune" if args.dry_run else "Pruned"
                print(f"{verb} {len(pruned)} worktree(s); skipped {len(skipped)}.")
                for item in pruned:
                    print(f"  - {item['session_id']} ({item['git_branch']}) @ {item['worktree_path']}")
                for item in skipped:
                    print(f"  skip {item['session_id']}: {item['reason']}")
            return 0
    except (
        FileNotFoundError,
        InvalidSessionIdError,
        TranscriptValidationError,
        WorktreeError,
        sqlite3.Error,
        ValueError,
        OSError,
    ) as exc:
        print(f"btr worktree: {exc}", file=sys.stderr)
        return 1

    return 0
