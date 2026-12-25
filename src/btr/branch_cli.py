"""CLI subcommands for Git-grade session branching powered by `cyclopts` + `cli_schemas`: `fork`, `fanout`, `diff`, `merge`, `tree`, `worktree`."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import cyclopts
from cyclopts import Parameter

from . import session_ops
from .cli_schemas import DEFAULT_BRANCH_EXEC_OPTS, DEFAULT_MERGE_OPTS, BranchExecOpts, MergeOpts, run_cli_app
from .commands import format_branch_diff, format_merge_message
from .config import btr_home, ensure_home, memory_db_path
from .events import HarnessEvent, ModelCallEvent, ToolEndEvent, ToolStartEvent
from .fanout import (
    FanoutStrategy,
    ForkRunSpec,
    RecursionDepthError,
    auto_merge_branches,
    fanout_forks,
    format_fanout_summary,
    integrate_branch_git_only,
    run_fork_headless,
)
from .memory import MemoryReader, format_session_tree
from .readonly_shell import ReadOnlySandboxUnavailableError
from .registry import registered_providers
from .session import InvalidSessionIdError, Session, SessionBusy, SessionStore
from .shell import ShellNotFoundError
from .transcript import TranscriptValidationError
from .worktree import WorktreeError, detect_git_repo, generate_git_patch, inspect_git_branch, remove_git_worktree

__all__ = ["cmd_diff", "cmd_fanout", "cmd_fork", "cmd_merge", "cmd_tree", "cmd_worktree"]

_BRANCH_ERRORS = (
    FileNotFoundError, InvalidSessionIdError, ReadOnlySandboxUnavailableError, RecursionDepthError,
    SessionBusy, ShellNotFoundError, TranscriptValidationError, WorktreeError, UnicodeDecodeError,
    sqlite3.Error, ValueError, OSError,
)


def _dump_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def _guarded(prog: str, fn: Callable[[], int]) -> int:
    try:
        return fn()
    except _BRANCH_ERRORS as exc:
        print(f"{prog}: {exc}", file=sys.stderr)
        return 1


def _resolve_source_session_id(store: SessionStore, explicit: str | None) -> str:
    if explicit:
        return store.resolve(explicit)
    if env_sid := (os.environ.get("BTR_SESSION_ID") or "").strip():
        return store.resolve(env_sid)
    if latest := store.find_latest_for_cwd(Path.cwd()):
        return latest
    raise FileNotFoundError("no session specified and no active ($BTR_SESSION_ID) or recent session found for current directory")


def _read_prompt_arg(raw: str) -> str:
    text = sys.stdin.read() if raw == "-" else raw
    if not text.strip():
        raise ValueError("prompt cannot be empty")
    return text


def _validate_provider(provider: str | None) -> None:
    if provider is not None and provider not in ("auto", *registered_providers()):
        raise ValueError(f"invalid --provider {provider!r}")


def _serialize_merge_outcome(target_id: str, result: session_ops.MergeResult | session_ops.MultiMergeResult) -> dict[str, Any]:
    if isinstance(result, session_ops.MultiMergeResult):
        return {"target_session_id": target_id, "mode": result.mode, "dry_run": result.dry_run, "est_tokens_added": result.est_tokens_added, "merged": [dataclasses.asdict(m) for m in result.merged], "skipped": [{"branch_session_id": b, "reason": r} for b, r in result.skipped]}
    return {"target_session_id": target_id, **dataclasses.asdict(result)}


def _progress_printer(prefix: str) -> Callable[[HarnessEvent], None]:
    def _on(ev: HarnessEvent) -> None:
        if isinstance(ev, ModelCallEvent):
            print(f"{prefix}turn {ev.turn}: thinking...", file=sys.stderr, flush=True)
        elif isinstance(ev, ToolStartEvent):
            print(f"{prefix}tool: {ev.call.description or ev.call.command[:60]}", file=sys.stderr, flush=True)
        elif isinstance(ev, ToolEndEvent):
            print(f"{prefix}tool exit={ev.exit_code} ({ev.duration_s:.1f}s)", file=sys.stderr, flush=True)
    return _on


def cmd_fork(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr fork", help="Fork a btr session into an independent branch (prefix-cache-preserving by default).", help_format="plaintext")

    @app.default
    def _run(
        session_id: str | None = None, *, title: str | None = None,
        run_prompt: Annotated[str | None, Parameter(name=["--run", "-p"])] = None,
        worktree_branch: Annotated[str | None, Parameter(name="--worktree-branch")] = None,
        worktree_path: Annotated[str | None, Parameter(name="--worktree-path")] = None,
        opts: Annotated[BranchExecOpts, Parameter(name="*")] = DEFAULT_BRANCH_EXEC_OPTS,
    ) -> int:
        def _go() -> int:
            _validate_provider(opts.provider)
            merge_mode, git_action = opts.resolved_merge_mode, opts.resolved_git_action
            if run_prompt is None:
                for flag, on in (("--merge", merge_mode is not None), ("--readonly", opts.readonly), ("--verify", bool(opts.verify)), ("--git-apply / --git-merge / --cleanup-worktree", bool(git_action or opts.cleanup_worktree))):
                    if on:
                        raise ValueError(f"{flag} requires --run / -p")
            if opts.cleanup_worktree and merge_mode is None and git_action is None:
                raise ValueError("--cleanup-worktree requires --merge or --git-apply/--git-merge")
            use_wt, raw_home = bool(opts.worktree or worktree_branch or worktree_path or opts.copy_dirty), (opts.home or default_home)
            store = SessionStore(ensure_home(Path(raw_home) if raw_home else None))
            parent_id = _resolve_source_session_id(store, session_id)
            if run_prompt is None:
                with store.open_readonly(parent_id) as ps, session_ops.fork(store, ps, title=title, preserve_cache=not opts.no_cache, workdir=opts.workdir, worktree=use_wt, worktree_branch=worktree_branch, worktree_path=worktree_path, copy_dirty=opts.copy_dirty) as forked:
                    m = forked.meta
                    payload: dict[str, Any] = {
                        "session_id": forked.session_id, "parent_id": m.parent_id, "title": m.title, "fork_item_index": m.fork_item_index,
                        "cache_shared": bool(m.cache_origin_session_id), "cache_origin_session_id": m.cache_origin_session_id,
                        "workdir": str(forked.workdir), "transcript_path": str(forked.transcript.path),
                        **({k: v for k, v in (("worktree_path", m.worktree_path), ("git_branch", m.git_branch), ("git_base_commit", m.git_base_commit)) if v}),
                    }
                if opts.as_json:
                    print(_dump_json(payload))
                else:
                    wt_lbl = f", wt:{payload['git_branch']}" if payload.get("git_branch") else ""
                    print(f"Forked {payload['parent_id']} -> {payload['session_id']} ({payload['title']!r}, fork@{payload['fork_item_index']}, {'cache-shared' if payload['cache_shared'] else 'fresh-cache'}{wt_lbl})")
                    if payload.get("worktree_path"):
                        print(f"  worktree: {payload['worktree_path']} (branch {payload.get('git_branch', '')})")
                    print(f"  resume:   btr --session {payload['session_id']}\n  diff:     btr diff {payload['session_id']}")
                return 0

            spec = ForkRunSpec(
                prompt=_read_prompt_arg(run_prompt), title=title, model=opts.model, provider=opts.provider, reasoning_effort=opts.reasoning_effort,
                max_turns=opts.max_turns, preserve_cache=not opts.no_cache, workdir=opts.workdir, worktree=use_wt, worktree_branch=worktree_branch,
                worktree_path=worktree_path, copy_dirty=opts.copy_dirty, readonly=opts.readonly, sandbox=opts.sandbox, allow_network=opts.allow_network,
                timeout_s=opts.timeout, verify_cmd=opts.verify, verify_timeout_s=opts.verify_timeout,
            )
            res = asyncio.run(run_fork_headless(store, parent_id, spec, max_depth=opts.max_depth, on_event=None if opts.quiet else _progress_printer("[fork] ")))
            merge_res: session_ops.MergeResult | session_ops.MultiMergeResult | None = None
            merge_skipped, git_int, git_skipped = "", None, ""
            if merge_mode is not None:
                if res.status == "done":
                    merge_res, merge_skipped = auto_merge_branches(store, res.parent_id, [res.session_id], merge_mode=merge_mode, summary=opts.merge_summary, git_action=git_action, cleanup_worktree=opts.cleanup_worktree, force_cleanup=bool(git_action == "apply"), delete_branch=opts.delete_branch)
                else:
                    merge_skipped = f"branch finished with status={res.status!r}"
            elif git_action is not None:
                if res.status == "done":
                    git_int, git_skipped = integrate_branch_git_only(store, res.parent_id, [res.session_id], git_action=git_action, cleanup_worktree=opts.cleanup_worktree, force_cleanup=bool(git_action == "apply"), delete_branch=opts.delete_branch)
                else:
                    git_skipped = f"branch finished with status={res.status!r}"

            if opts.as_json:
                out = {
                    **res.to_dict(),
                    **({"merge_mode": merge_mode} if merge_mode is not None else {}),
                    **({"merge": _serialize_merge_outcome(res.parent_id, merge_res)} if merge_res is not None else {}),
                    **({"merge_skipped_reason": merge_skipped} if merge_skipped else {}),
                    **({"git_integration": git_int.to_dict()} if git_int is not None else {}),
                    **({"git_skipped_reason": git_skipped} if git_skipped else {}),
                }
                print(_dump_json(out))
            else:
                if res.response:
                    print(res.response)
                elif res.error:
                    print(f"btr fork: {res.error}", file=sys.stderr)
                if not opts.quiet:
                    flags = ["cache" if res.cache_shared else "fresh", *(["ro"] if res.readonly else []), *([f"wt:{res.git_branch}"] if res.git_branch else []), *([f"verify=ok {res.verify_duration_s:.1f}s"] if res.verify_passed is True else ([f"verify=exit {res.verify_exit}"] if res.verify_passed is False else []))]
                    print(f"[fork {res.session_id}] status={res.status} turns={res.turns} tools={res.tool_calls} dur={res.duration_s:.1f}s ({', '.join(flags)})", file=sys.stderr)
                    if merge_res is not None:
                        print(format_merge_message(merge_res), file=sys.stderr)
                    elif merge_skipped:
                        print(f"[fork] auto-merge skipped: {merge_skipped}", file=sys.stderr)
                    if git_int is not None:
                        print(f"[fork] git-{git_int.git_result.action}: {git_int.git_result.summary}", file=sys.stderr)
                    elif git_skipped:
                        print(f"[fork] git integration skipped: {git_skipped}", file=sys.stderr)
            return 0 if res.status == "done" else 1

        return _guarded("btr fork", _go)

    return run_cli_app(app, argv, prog="btr fork")


def _load_prompts_file(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    if not (stripped := raw.strip()):
        raise ValueError(f"prompts file {path} is empty")
    if stripped.startswith("["):
        data = json.loads(stripped)
        if not isinstance(data, list) or not data:
            raise ValueError(f"prompts file {path} JSON must be a non-empty list")
        entries: list[dict[str, Any]] = []
        for i, item in enumerate(data):
            if isinstance(item, str) and item.strip():
                entries.append({"prompt": item.strip()})
            elif isinstance(item, dict) and isinstance(item.get("prompt"), str) and item["prompt"].strip():
                entries.append(dict(item))
            else:
                raise ValueError(f"prompts file {path} item #{i} must be a non-empty string or object with 'prompt'")
        return entries
    if not (lines := [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]):
        raise ValueError(f"prompts file {path} contains no non-comment prompt lines")
    return [{"prompt": ln} for ln in lines]


def cmd_fanout(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr fanout", help="Spawn N prefix-cache-preserving forked branches in parallel (`all` or `--race`).", help_format="plaintext")

    @app.default
    def _run(
        session_id: str | None = None, *,
        prompts: Annotated[list[str] | None, Parameter(name=["-p", "--prompt"], consume_multiple=False)] = None,
        prompts_file: Annotated[str | None, Parameter(name="--prompts-file")] = None,
        models: str | None = None, titles: str | None = None, concurrency: int = 4,
        race: Annotated[bool, Parameter(negative="")] = False,
        cleanup_losers: Annotated[bool, Parameter(name="--cleanup-losers", negative="")] = False,
        opts: Annotated[BranchExecOpts, Parameter(name="*")] = DEFAULT_BRANCH_EXEC_OPTS,
    ) -> int:
        def _go() -> int:
            _validate_provider(opts.provider)
            merge_mode, git_action = opts.resolved_merge_mode, opts.resolved_git_action
            if opts.cleanup_worktree and merge_mode is None and git_action is None:
                raise ValueError("--cleanup-worktree requires --merge or --git-apply/--git-merge")
            entries: list[dict[str, Any]] = [{"prompt": _read_prompt_arg(p)} for p in (prompts or [])]
            if prompts_file:
                entries.extend(_load_prompts_file(Path(prompts_file).expanduser()))
            if not entries:
                raise ValueError("provide at least one `-p PROMPT` or `--prompts-file PATH`")
            if models_list := [m.strip() for m in (models or "").split(",") if m.strip()]:
                if len(entries) == 1:
                    base = entries[0]
                    entries = [{**base, "model": m, "title": base.get("title") or f"branch-{i + 1} ({m})"} for i, m in enumerate(models_list)]
                elif len(models_list) == len(entries):
                    entries = [{**e, "model": e.get("model") or m} for e, m in zip(entries, models_list, strict=True)]
                else:
                    raise ValueError(f"--models count ({len(models_list)}) must be 1 prompt expanded across models or match prompt count ({len(entries)})")
            titles_list = [t.strip() for t in (titles or "").split(",") if t.strip()]
            specs = [
                ForkRunSpec(
                    prompt=str(e["prompt"]), title=str(e.get("title") or (titles_list[i] if i < len(titles_list) else f"fanout-{i + 1}")),
                    model=e["model"] if e.get("model") is not None else opts.model, provider=e["provider"] if e.get("provider") is not None else opts.provider,
                    reasoning_effort=e["reasoning_effort"] if e.get("reasoning_effort") is not None else opts.reasoning_effort,
                    max_turns=e["max_turns"] if e.get("max_turns") is not None else opts.max_turns,
                    preserve_cache=bool(e["preserve_cache"]) if "preserve_cache" in e else (not opts.no_cache),
                    workdir=e["workdir"] if e.get("workdir") is not None else opts.workdir,
                    worktree=bool(e["worktree"]) if "worktree" in e else bool(opts.worktree or opts.copy_dirty),
                    worktree_branch=e.get("worktree_branch"), worktree_path=e.get("worktree_path"),
                    copy_dirty=bool(e["copy_dirty"]) if "copy_dirty" in e else bool(opts.copy_dirty),
                    readonly=bool(e["readonly"]) if "readonly" in e else opts.readonly, sandbox=str(e.get("sandbox") or opts.sandbox),
                    allow_network=bool(e["allow_network"]) if "allow_network" in e else opts.allow_network,
                    timeout_s=e["timeout_s"] if e.get("timeout_s") is not None else opts.timeout,
                    verify_cmd=e["verify_cmd"] if e.get("verify_cmd") is not None else opts.verify,
                    verify_timeout_s=float(e["verify_timeout_s"]) if e.get("verify_timeout_s") is not None else opts.verify_timeout,
                )
                for i, e in enumerate(entries)
            ]
            raw_home = opts.home or default_home
            store = SessionStore(ensure_home(Path(raw_home) if raw_home else None))
            parent_id = _resolve_source_session_id(store, session_id)
            strategy: FanoutStrategy = "race" if race else "all"

            def _on_ev(idx: int, sid: str, ev: HarnessEvent) -> None:
                tag = f"[#{idx + 1} {sid[:12]}]" if sid else f"[#{idx + 1}]"
                if isinstance(ev, ModelCallEvent):
                    print(f"{tag} turn {ev.turn}: thinking...", file=sys.stderr, flush=True)
                elif isinstance(ev, ToolStartEvent):
                    print(f"{tag} tool: {ev.call.description or ev.call.command[:50]}", file=sys.stderr, flush=True)

            fr = asyncio.run(fanout_forks(
                store, parent_id, specs, strategy=strategy, concurrency=concurrency, max_depth=opts.max_depth,
                merge_mode=merge_mode, merge_summary=opts.merge_summary, git_action=git_action, cleanup_worktree=opts.cleanup_worktree,
                cleanup_losers=cleanup_losers, force_cleanup=bool(git_action == "apply"), delete_branch=opts.delete_branch,
                on_branch_event=None if opts.quiet else _on_ev,
            ))
            if opts.as_json:
                print(_dump_json({
                    "parent_id": fr.parent_id, "strategy": fr.strategy, "winner_session_id": fr.winner_session_id,
                    "duration_s": round(fr.duration_s, 3), "results": [r.to_dict() for r in fr.results],
                    **({"merge_mode": fr.merged_mode} if fr.merged_mode else {}),
                    **({"merge": _serialize_merge_outcome(fr.parent_id, fr.merge_result)} if fr.merge_result is not None else {}),
                    **({"merge_skipped_reason": fr.merge_skipped_reason} if fr.merge_skipped_reason else {}),
                    **({"git_integration": fr.git_integration.to_dict()} if fr.git_integration is not None else {}),
                    **({"git_skipped_reason": fr.git_skipped_reason} if fr.git_skipped_reason else {}),
                    **({"cleaned_worktrees": list(fr.cleaned_worktrees)} if fr.cleaned_worktrees else {}),
                }))
            else:
                print(format_fanout_summary(fr))
            return 0 if any(r.status == "done" for r in fr.results) else 1

        return _guarded("btr fanout", _go)

    return run_cli_app(app, argv, prog="btr fanout")


def cmd_diff(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr diff", help="Inspect a forked branch's divergence, indices, and token budgets read-only.", help_format="plaintext")

    @app.default
    def _run(
        first: str, second: str | None = None, *, target: Annotated[str | None, Parameter(name="--into")] = None,
        force: Annotated[bool, Parameter(negative="")] = False, patch: Annotated[bool, Parameter(negative="")] = False,
        as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, home: str | None = default_home,
    ) -> int:
        def _go() -> int:
            store = SessionStore(btr_home(Path(home) if home else None), readonly=True)

            def _render_patch(ts: Session, bs: Session) -> str:
                if not (bs.meta.worktree_path or bs.meta.git_branch):
                    raise WorktreeError(f"branch {bs.session_id!r} has no associated git worktree")
                prior = "" if force else next((c.last_applied_tree for c in ts.meta.merged_branches if c.branch_session_id == bs.session_id and c.last_applied_tree), "")
                try:
                    _, _, th, _, _ = detect_git_repo(ts.workdir)
                except WorktreeError:
                    th = ""
                return generate_git_patch(bs.meta.worktree_path, base_commit=bs.meta.git_base_commit, base_tree=bs.meta.git_base_tree, last_applied_tree=prior, target_head=th, git_branch=bs.meta.git_branch, repo_root=bs.meta.worktree_repo_root).decode("utf-8", errors="replace")

            if second is not None:
                if target is not None:
                    raise ValueError("cannot specify both two positional session IDs and --into")
                with store.open_readonly(store.resolve(first)) as ts, store.open_readonly(store.resolve(second)) as bs:
                    diff, patch_text = session_ops.diff_branch(ts, bs, force=force), (_render_patch(ts, bs) if patch else "")
            else:
                b_id = store.resolve(first)
                with store.open_readonly(b_id) as bs:
                    raw_t = target or bs.meta.parent_id or (os.environ.get("BTR_SESSION_ID") or "").strip()
                    if not raw_t:
                        raise ValueError(f"branch {b_id!r} has no parent_id; specify --into <target_id> or pass `<target> <branch>`")
                    with store.open_readonly(store.resolve(raw_t)) as ts:
                        diff, patch_text = session_ops.diff_branch(ts, bs, force=force), (_render_patch(ts, bs) if patch else "")
            if as_json:
                data = {**dataclasses.asdict(diff), "preview_items": [{"index": i, "role": r, "preview": p} for i, r, p in diff.preview_items], **({"git_patch": patch_text} if patch else {})}
                print(_dump_json(data))
            elif patch:
                sys.stdout.write(patch_text)
            else:
                print(format_branch_diff(diff, sanitize=True))
            return 0

        return _guarded("btr diff", _go)

    return run_cli_app(app, argv, prog="btr diff")


def cmd_merge(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr merge", help="Fold one or more forked branches into a target session (append-only, incremental).", help_format="plaintext")

    @app.default
    def _run(
        *branches: str, target: Annotated[str | None, Parameter(name="--into")] = None,
        git_only: Annotated[bool, Parameter(name="--git-only", negative="")] = False,
        as_json: Annotated[bool, Parameter(name="--json", negative="")] = False,
        home: str | None = default_home, opts: Annotated[MergeOpts, Parameter(name="*")] = DEFAULT_MERGE_OPTS,
    ) -> int:
        if not branches:
            print("btr merge: provide at least one branch session ID", file=sys.stderr)
            raise SystemExit(2)

        def _go() -> int:
            mode, git_action, cleanup_wt = opts.resolved_mode, opts.git_action, opts.effective_cleanup_worktree
            if len(branches) > 1 and opts.items_spec is not None:
                raise ValueError("--items can only be used when merging a single branch")
            if len(branches) > 1 and (git_action != "none" or cleanup_wt or git_only):
                raise ValueError("--git-apply/--git-merge/--cleanup-worktree/--git-only can only be used with a single branch")
            if git_only and git_action == "none":
                raise ValueError("--git-only requires --git-apply or --git-merge")
            if git_only and (opts.items_spec is not None or opts.summary is not None):
                raise ValueError("--git-only cannot be combined with --items or --summary")

            store = SessionStore(ensure_home(Path(home) if home else None))
            branch_ids = [store.resolve(q) for q in branches]
            if target:
                target_id = store.resolve(target)
            else:
                parents = set()
                for bid in branch_ids:
                    with store.open_readonly(bid) as bs:
                        if bs.meta.parent_id:
                            parents.add(bs.meta.parent_id)
                if len(parents) == 1:
                    target_id = store.resolve(next(iter(parents)))
                elif env_sid := (os.environ.get("BTR_SESSION_ID") or "").strip():
                    target_id = store.resolve(env_sid)
                else:
                    raise ValueError("could not infer target session (branches have no single common parent_id); pass --into <target_id>")
            if any(bid == target_id for bid in branch_ids):
                raise ValueError("cannot merge a session into itself")

            if git_only:
                go_res, go_err = integrate_branch_git_only(store, target_id, [branch_ids[0]], git_action=git_action, cleanup_worktree=cleanup_wt, force_cleanup=bool(opts.force_cleanup or git_action == "apply"), delete_branch=opts.delete_branch, dry_run=opts.dry_run)
                if go_res is None:
                    raise WorktreeError(go_err or "git-only integration failed")
                if as_json:
                    print(_dump_json({"git_only": True, "git_integration": go_res.to_dict()}))
                else:
                    print(f"{'[dry-run] ' if opts.dry_run else ''}Git-{go_res.git_result.action} {go_res.branch_session_id} -> {target_id}: {go_res.git_result.summary}")
                    if go_res.worktree_cleanup is not None and go_res.worktree_cleanup.removed_worktree:
                        print(f"Removed worktree: {go_res.worktree_cleanup.worktree_path}")
                return 0

            with contextlib.ExitStack() as stack:
                ts = stack.enter_context((store.open_readonly if opts.dry_run else store.open)(target_id))
                bss = [stack.enter_context(store.open_readonly(bid)) for bid in branch_ids]
                result: session_ops.MergeResult | session_ops.MultiMergeResult = (
                    session_ops.merge(ts, bss[0], mode=mode, summary=opts.summary, items_spec=opts.items_spec, force=opts.force, dry_run=opts.dry_run, git_action=git_action, cleanup_worktree=cleanup_wt, force_cleanup=bool(opts.force_cleanup or git_action == "apply"), delete_branch=opts.delete_branch)
                    if len(bss) == 1
                    else session_ops.merge_many(ts, bss, mode=mode, summary=opts.summary, force=opts.force, dry_run=opts.dry_run)
                )
            print(_dump_json(_serialize_merge_outcome(target_id, result)) if as_json else format_merge_message(result))
            return 0

        return _guarded("btr merge", _go)

    return run_cli_app(app, argv, prog="btr merge")


def cmd_tree(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr tree", help="Render the fork/merge lineage DAG of saved btr sessions read-only.", help_format="plaintext")

    @app.default
    def _run(session_id: str | None = None, *, limit: int = 200, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, home: str | None = default_home) -> int:
        def _go() -> int:
            if limit < 1:
                raise ValueError("--limit must be >= 1")
            rh = btr_home(Path(home) if home else None)
            db = memory_db_path(rh)
            if not db.is_file():
                print(_dump_json({"focus_session_id": "", "roots": [], "nodes": {}, "children": {}, "total_nodes": 0, "truncated": False}) if as_json else "(no sessions yet)")
                return 0
            focus_id: str | None = None
            if session_id:
                try:
                    focus_id = SessionStore(rh, readonly=True).resolve(session_id)
                except FileNotFoundError:
                    focus_id = session_id.strip()
            with MemoryReader(db) as reader:
                tree = reader.session_tree(focus_id, source="btr", limit=limit)
            print(_dump_json(tree) if as_json else format_session_tree(tree, current_session_id=focus_id or (os.environ.get("BTR_SESSION_ID") or "").strip() or None, sanitize=True))
            return 0

        return _guarded("btr tree", _go)

    return run_cli_app(app, argv, prog="btr tree")


def _collect_worktree_entries(home: Path, store: SessionStore) -> list[dict[str, Any]]:
    db, merged_map, cands = memory_db_path(home), {}, []
    if db.is_file():
        with MemoryReader(db) as reader:
            tree = reader.session_tree(None, source="btr", limit=500)
        for sid, node in tree.get("nodes", {}).items():
            if node.get("worktree_path") or node.get("git_branch"):
                cands.append(sid)
                merged_map[sid] = list(node.get("merged_into") or [])
    entries: list[dict[str, Any]] = []
    for sid in cands:
        with contextlib.suppress(FileNotFoundError, InvalidSessionIdError, TranscriptValidationError, OSError), store.open_readonly(sid) as sess:
            m = sess.meta
            if not (m.worktree_path or m.git_branch):
                continue
            gd = inspect_git_branch(m.worktree_path, base_commit=m.git_base_commit, base_tree=m.git_base_tree, git_branch=m.git_branch, repo_root=m.worktree_repo_root)
            entries.append({"session_id": sid, "parent_id": m.parent_id, "title": m.title, "worktree_path": m.worktree_path, "repo_root": m.worktree_repo_root or gd.repo_root, "git_branch": m.git_branch or gd.git_branch, "base_commit": m.git_base_commit, "worktree_exists": gd.worktree_exists, "commits_ahead": gd.commits_ahead, "dirty_files": gd.dirty_files, "files_changed": len(gd.files_changed), "insertions": gd.insertions, "deletions": gd.deletions, "merged_into": merged_map.get(sid, []), "error": gd.error})
    return entries


def cmd_worktree(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr worktree", help="List, remove, or safely prune git worktrees coupled to forked sessions.", help_format="plaintext")

    @app.command(name="list")
    def _list(*, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, home: str | None = default_home) -> int:
        def _go() -> int:
            h = btr_home(Path(home) if home else None)
            entries = _collect_worktree_entries(h, SessionStore(h, readonly=True))
            if as_json:
                print(_dump_json(entries))
            elif not entries:
                print("(no worktree-backed sessions found)")
            else:
                for e in entries:
                    print(f"{e['session_id']}{f' ({e['title']})' if e['title'] else ''}  [{'active' if e['worktree_exists'] else 'removed'}, {'merged' if e['merged_into'] else 'unmerged'}]  branch={e['git_branch']}  +{e['commits_ahead']}c {e['dirty_files']}d {e['files_changed']}f\n  path: {e['worktree_path']}")
            return 0
        return _guarded("btr worktree", _go)

    @app.command
    def remove(session_id: str, *, force: Annotated[bool, Parameter(negative="")] = False, delete_branch: Annotated[bool, Parameter(name="--delete-branch", negative="")] = False, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, home: str | None = default_home) -> int:
        def _go() -> int:
            h = ensure_home(Path(home) if home else None)
            store = SessionStore(h)
            sid = store.resolve(session_id)
            with store.open_readonly(sid) as sess:
                if not sess.meta.worktree_path:
                    raise WorktreeError(f"session {sid!r} has no associated git worktree")
                wt_p, rr, gb = sess.meta.worktree_path, sess.meta.worktree_repo_root, sess.meta.git_branch
            res = remove_git_worktree(wt_p, repo_root=rr, git_branch=gb, force=force, delete_branch=delete_branch, home=h)
            if as_json:
                print(_dump_json({"session_id": sid, **dataclasses.asdict(res)}))
            else:
                bits = [*([f"removed worktree {res.worktree_path}"] if res.removed_worktree else []), *([f"deleted branch {res.git_branch}"] if res.deleted_branch else []), *([res.note] if res.note else [])]
                print(f"Session {sid}: " + ("; ".join(bits) or "no changes"))
            return 0
        return _guarded("btr worktree", _go)

    @app.command
    def prune(*, delete_branches: Annotated[bool, Parameter(name="--delete-branches", negative="")] = False, dry_run: Annotated[bool, Parameter(name="--dry-run", negative="")] = False, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, home: str | None = default_home) -> int:
        def _go() -> int:
            h = ensure_home(Path(home) if home else None)
            pruned: list[dict[str, Any]] = []
            skipped: list[dict[str, Any]] = []
            for e in _collect_worktree_entries(h, SessionStore(h)):
                sid = e["session_id"]
                if not e["merged_into"]:
                    skipped.append({"session_id": sid, "reason": "session not merged"})
                elif e["worktree_exists"] and e["dirty_files"] > 0:
                    skipped.append({"session_id": sid, "reason": f"{e['dirty_files']} dirty file(s)"})
                elif not e["worktree_exists"] and not delete_branches:
                    continue
                elif dry_run:
                    pruned.append({"session_id": sid, "worktree_path": e["worktree_path"], "git_branch": e["git_branch"], "dry_run": True})
                else:
                    try:
                        pruned.append({"session_id": sid, **dataclasses.asdict(remove_git_worktree(e["worktree_path"], repo_root=e["repo_root"], git_branch=e["git_branch"], force=False, delete_branch=delete_branches, home=h))})
                    except WorktreeError as exc:
                        skipped.append({"session_id": sid, "reason": str(exc)})
            if as_json:
                print(_dump_json({"dry_run": dry_run, "pruned": pruned, "skipped": skipped}))
            else:
                print(f"{'[dry-run] Would prune' if dry_run else 'Pruned'} {len(pruned)} worktree(s); skipped {len(skipped)}.")
                for item in pruned:
                    print(f"  - {item['session_id']} ({item['git_branch']}) @ {item['worktree_path']}")
                for item in skipped:
                    print(f"  skip {item['session_id']}: {item['reason']}")
            return 0
        return _guarded("btr worktree", _go)

    return run_cli_app(app, ["list", *argv] if (not argv or argv[0].startswith("-")) else argv, prog="btr worktree")
