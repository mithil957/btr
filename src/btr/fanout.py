"""Headless fork-and-run and parallel fan-out/fan-in (including speculative race) orchestration."""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from . import session_ops
from .events import HarnessEvent, RunFinishedEvent
from .protocols import Provider, ShellExecutor
from .readonly_shell import ReadOnlyShellExecutor
from .registry import ProviderFactory, create_provider
from .runtime import SessionRuntime
from .session import Session, SessionBusy, SessionStore
from .shell import build_shell_env, current_fork_depth, resolve_max_fork_depth
from .types import ProviderKind
from .worktree import (
    GitIntegrateAction,
    GitIntegrateResult,
    WorktreeCleanupResult,
    WorktreeError,
    apply_worktree_patch,
    inspect_git_branch,
    merge_worktree_branch,
    remove_git_worktree,
)

__all__ = [
    "FanoutResult",
    "FanoutStrategy",
    "ForkRunResult",
    "ForkRunSpec",
    "RecursionDepthError",
    "StandaloneGitIntegration",
    "auto_merge_branches",
    "check_fork_depth",
    "fanout_forks",
    "format_fanout_summary",
    "integrate_branch_git_only",
    "run_fork_headless",
]

type FanoutStrategy = Literal["all", "race"]
type ShellFactory = Callable[[Session, ForkRunSpec], ShellExecutor]


class RecursionDepthError(RuntimeError):
    """Raised when nested headless fork spawning would exceed `BTR_MAX_DEPTH`."""


@dataclass(slots=True, frozen=True, kw_only=True)
class ForkRunSpec:
    """Configuration for a single headless forked branch execution."""

    prompt: str
    title: str | None = None
    model: str | None = None
    provider: str | None = None
    reasoning_effort: str | None = None
    max_turns: int | None = None
    preserve_cache: bool = True
    workdir: Path | str | None = None
    worktree: bool = False
    worktree_branch: str | None = None
    worktree_path: Path | str | None = None
    copy_dirty: bool = False
    readonly: bool = False
    sandbox: str = "auto"
    allow_network: bool = False
    timeout_s: float | None = None
    verify_cmd: str | None = None
    verify_timeout_s: float = 120.0


@dataclass(slots=True, frozen=True, kw_only=True)
class ForkRunResult:
    """Structured outcome of a single headless forked branch run."""

    index: int
    session_id: str
    parent_id: str
    title: str
    prompt: str
    status: str
    response: str = ""
    turns: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    duration_s: float = 0.0
    cache_shared: bool = False
    readonly: bool = False
    depth: int = 1
    model: str = ""
    provider: str = ""
    worktree_path: str = ""
    git_branch: str = ""
    git_commits: int = 0
    git_dirty_files: int = 0
    git_files_changed: int = 0
    verify_exit: int | None = None
    verify_passed: bool | None = None
    verify_output: str = ""
    verify_duration_s: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "index": self.index,
            "session_id": self.session_id,
            "parent_id": self.parent_id,
            "title": self.title,
            "prompt": self.prompt,
            "status": self.status,
            "response": self.response,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "duration_s": round(self.duration_s, 3),
            "cache_shared": self.cache_shared,
            "readonly": self.readonly,
            "depth": self.depth,
            "model": self.model,
            "provider": self.provider,
            "error": self.error,
        }
        if self.worktree_path or self.git_branch:
            d["worktree_path"] = self.worktree_path
            d["git_branch"] = self.git_branch
            d["git_commits"] = self.git_commits
            d["git_dirty_files"] = self.git_dirty_files
            d["git_files_changed"] = self.git_files_changed
        if self.verify_passed is not None or self.verify_exit is not None:
            d["verify_passed"] = self.verify_passed
            d["verify_exit"] = self.verify_exit
            d["verify_duration_s"] = round(self.verify_duration_s, 3)
            if self.verify_output:
                d["verify_output"] = self.verify_output
        return d


@dataclass(slots=True, frozen=True, kw_only=True)
class StandaloneGitIntegration:
    """Lock-free git-only integration outcome (used when a live parent agent applies a branch worktree)."""

    branch_session_id: str
    target_session_id: str
    git_result: GitIntegrateResult
    worktree_cleanup: WorktreeCleanupResult | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "branch_session_id": self.branch_session_id,
            "target_session_id": self.target_session_id,
            "action": self.git_result.action,
            "target_repo_root": self.git_result.target_repo_root,
            "git_branch": self.git_result.git_branch,
            "commits_merged": self.git_result.commits_merged,
            "files_changed": list(self.git_result.files_changed),
            "insertions": self.git_result.insertions,
            "deletions": self.git_result.deletions,
            "dry_run": self.git_result.dry_run,
            "summary": self.git_result.summary,
        }
        if self.worktree_cleanup is not None:
            d["worktree_cleanup"] = {
                "worktree_path": self.worktree_cleanup.worktree_path,
                "git_branch": self.worktree_cleanup.git_branch,
                "removed_worktree": self.worktree_cleanup.removed_worktree,
                "deleted_branch": self.worktree_cleanup.deleted_branch,
                "note": self.worktree_cleanup.note,
            }
        return d


@dataclass(slots=True, frozen=True, kw_only=True)
class FanoutResult:
    """Aggregated result of a parallel fan-out or speculative race across N forked branches."""

    parent_id: str
    strategy: FanoutStrategy
    results: tuple[ForkRunResult, ...]
    winner_session_id: str = ""
    duration_s: float = 0.0
    merged_mode: str = ""
    merge_result: session_ops.MergeResult | session_ops.MultiMergeResult | None = None
    merge_skipped_reason: str = ""
    git_integration: StandaloneGitIntegration | None = None
    git_skipped_reason: str = ""
    cleaned_worktrees: tuple[str, ...] = ()


def check_fork_depth(
    *,
    current_depth: int | None = None,
    max_depth: int | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, int]:
    """Validate recursion budget and return `(next_depth, resolved_max_depth)`."""
    cur = current_fork_depth(env) if current_depth is None else max(0, int(current_depth))
    limit = resolve_max_fork_depth(max_depth, env=env)
    if cur >= limit:
        raise RecursionDepthError(
            f"fork recursion guard triggered: current BTR_DEPTH={cur} >= max_depth={limit} "
            "(increase --max-depth / BTR_MAX_DEPTH to allow deeper nesting)"
        )
    return cur + 1, limit


def _apply_spec_config_overrides(session: Session, spec: ForkRunSpec) -> ProviderFactory | None:
    """Apply `spec` model/provider/reasoning/max_turns overrides on *session* and return optional custom factory."""
    updates: dict[str, Any] = {}
    custom_factory: ProviderFactory | None = None

    if spec.model is not None:
        clean = spec.model.strip()
        updates["model"] = None if (not clean or clean.lower() in ("default", "none")) else clean
    if spec.reasoning_effort is not None:
        updates["reasoning_effort"] = spec.reasoning_effort
    if spec.max_turns is not None:
        if spec.max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {spec.max_turns}")
        updates["max_turns"] = spec.max_turns
    if spec.provider is not None:
        raw_prov = spec.provider.strip()
        try:
            updates["provider"] = ProviderKind(raw_prov)
        except ValueError:
            chosen = raw_prov

            def _factory(*, home: Path, config: Any, shell_name: str) -> Provider:
                return create_provider(chosen, home=home, config=config, shell_name=shell_name)

            custom_factory = _factory

    if updates:
        session.update_config(**updates)
        if "model" in updates:
            session.update_meta(model=updates["model"] or "")
    return custom_factory


def _update_boundary_shell(session: Session, shell_name: str) -> None:
    """Record *shell_name* on the child's own `ForkBoundary` when it differs from `cache_origin_shell`."""
    origin_shell = session.meta.cache_origin_shell
    bounds = session.meta.fork_boundaries
    if not origin_shell or not bounds or shell_name == origin_shell:
        return
    last = bounds[-1]
    if last.session_id != session.session_id or last.shell == shell_name:
        return
    updated = (*bounds[:-1], replace(last, shell=shell_name))
    session.update_meta(fork_boundaries=updated)


async def _run_turn_to_completion(
    runtime: SessionRuntime,
    prompt: str,
    on_event: Callable[[HarnessEvent], None] | None,
) -> RunFinishedEvent:
    finished: RunFinishedEvent | None = None
    async for ev in runtime.run_turn(prompt):
        if on_event is not None:
            on_event(ev)
        if isinstance(ev, RunFinishedEvent):
            finished = ev
    if finished is None:
        return RunFinishedEvent(
            status="error",
            response="turn ended without completion event",
            turns=0,
            tool_calls=0,
            transcript_edits=0,
        )
    return finished


async def run_fork_headless(
    store: SessionStore,
    parent_id: str,
    spec: ForkRunSpec,
    *,
    index: int = 0,
    current_depth: int | None = None,
    max_depth: int | None = None,
    provider_factory: ProviderFactory | None = None,
    provider: Provider | None = None,
    shell: ShellExecutor | None = None,
    shell_factory: ShellFactory | None = None,
    on_event: Callable[[HarnessEvent], None] | None = None,
    on_runtime_created: Callable[[SessionRuntime], None] | None = None,
) -> ForkRunResult:
    """Fork *parent_id* lock-free and execute *spec.prompt* headlessly inside the new branch."""
    if not spec.prompt.strip():
        raise ValueError("fork run prompt cannot be empty")
    next_depth, resolved_max_depth = check_fork_depth(current_depth=current_depth, max_depth=max_depth)

    t0 = time.monotonic()
    resolved_parent = store.resolve(parent_id)
    with store.open_readonly(resolved_parent) as parent_sess:
        forked = session_ops.fork(
            store,
            parent_sess,
            title=spec.title,
            preserve_cache=spec.preserve_cache,
            workdir=spec.workdir,
            worktree=spec.worktree,
            worktree_branch=spec.worktree_branch,
            worktree_path=spec.worktree_path,
            copy_dirty=spec.copy_dirty,
        )

    runtime: SessionRuntime | None = None
    try:
        custom_factory = _apply_spec_config_overrides(forked, spec)
        effective_factory = provider_factory if provider_factory is not None else custom_factory

        resolved_shell: ShellExecutor | None = shell
        if resolved_shell is None and shell_factory is not None:
            resolved_shell = shell_factory(forked, spec)
        if resolved_shell is None and spec.readonly:
            resolved_shell = ReadOnlyShellExecutor(
                home=store.home,
                session_dir=forked.session_dir,
                sandbox=spec.sandbox,
                allow_network=spec.allow_network,
            )
        if resolved_shell is not None:
            _update_boundary_shell(forked, resolved_shell.shell_name)

        child_env = {
            "BTR_DEPTH": str(next_depth),
            "BTR_MAX_DEPTH": str(resolved_max_depth),
        }
        runtime = SessionRuntime.from_session(
            store=store,
            session=forked,
            shell=resolved_shell,
            provider_factory=effective_factory,
            provider=provider,
            resumed=False,
            extra_env=child_env,
        )
    except BaseException:
        if runtime is None:
            forked.close()
        raise

    if on_runtime_created is not None:
        on_runtime_created(runtime)

    sid = runtime.session_id
    pid = runtime.parent_id or resolved_parent
    title = runtime.title
    cache_shared = bool(forked.meta.cache_origin_session_id)
    is_ro = bool(spec.readonly or getattr(runtime.shell, "is_readonly", False))
    base_in = forked.meta.input_tokens
    base_cached = forked.meta.cached_tokens
    base_out = forked.meta.output_tokens

    try:
        coro = _run_turn_to_completion(runtime, spec.prompt, on_event)
        if spec.timeout_s is not None and spec.timeout_s > 0:
            finished = await asyncio.wait_for(coro, timeout=spec.timeout_s)
        else:
            finished = await coro
        sess = runtime.session or forked
        git_commits = 0
        git_dirty = 0
        git_files = 0
        if sess.meta.worktree_path or sess.meta.git_branch:
            gd = inspect_git_branch(
                sess.meta.worktree_path,
                base_commit=sess.meta.git_base_commit,
                git_branch=sess.meta.git_branch,
                repo_root=sess.meta.worktree_repo_root,
            )
            if not gd.error:
                git_commits = gd.commits_ahead
                git_dirty = gd.dirty_files
                git_files = len(gd.files_changed)

        final_status = finished.status
        final_error = "" if finished.status == "done" else (finished.response if finished.status == "error" else "")
        verify_exit: int | None = None
        verify_passed: bool | None = None
        verify_output = ""
        verify_dur = 0.0
        if finished.status == "done" and spec.verify_cmd and spec.verify_cmd.strip():
            v_timeout = max(1, int(spec.verify_timeout_s))
            v_env = build_shell_env(
                home=sess.home,
                memory_db=sess.db_path,
                session_dir=sess.session_dir,
                session_id=sess.session_id,
                transcript_path=sess.transcript.path,
                parent_session_id=sess.meta.parent_id or None,
                extra_env=child_env,
            )
            vres = await runtime.shell.run(
                spec.verify_cmd,
                cwd=sess.workdir,
                timeout_s=v_timeout,
                out_file=sess.out_dir / "verify.txt",
                env=v_env,
                max_chars=4000,
            )
            verify_exit = vres.exit_code
            verify_passed = vres.exit_code == 0
            verify_dur = vres.duration_s
            verify_output = vres.shown_output.strip()[:2000]
            if not verify_passed:
                final_status = "verify_failed"
                final_error = f"verification command exited {verify_exit}"

        return ForkRunResult(
            index=index,
            session_id=sid,
            parent_id=pid,
            title=sess.meta.title or title,
            prompt=spec.prompt,
            status=final_status,
            response=finished.response,
            turns=finished.turns,
            tool_calls=finished.tool_calls,
            input_tokens=max(0, sess.meta.input_tokens - base_in),
            cached_tokens=max(0, sess.meta.cached_tokens - base_cached),
            output_tokens=max(0, sess.meta.output_tokens - base_out),
            duration_s=time.monotonic() - t0,
            cache_shared=cache_shared,
            readonly=is_ro,
            depth=next_depth,
            model=sess.meta.model or (sess.config.model or ""),
            provider=runtime.provider.name,
            worktree_path=sess.meta.worktree_path,
            git_branch=sess.meta.git_branch,
            git_commits=git_commits,
            git_dirty_files=git_dirty,
            git_files_changed=git_files,
            verify_exit=verify_exit,
            verify_passed=verify_passed,
            verify_output=verify_output,
            verify_duration_s=verify_dur,
            error=final_error,
        )
    except TimeoutError:
        runtime.cancel()
        sess = runtime.session or forked
        return ForkRunResult(
            index=index,
            session_id=sid,
            parent_id=pid,
            title=sess.meta.title or title,
            prompt=spec.prompt,
            status="timeout",
            response="",
            turns=sess.meta.turn,
            tool_calls=sess.meta.tool_calls,
            input_tokens=max(0, sess.meta.input_tokens - base_in),
            cached_tokens=max(0, sess.meta.cached_tokens - base_cached),
            output_tokens=max(0, sess.meta.output_tokens - base_out),
            duration_s=time.monotonic() - t0,
            cache_shared=cache_shared,
            readonly=is_ro,
            depth=next_depth,
            model=sess.meta.model or (sess.config.model or ""),
            provider=runtime.provider.name,
            worktree_path=sess.meta.worktree_path,
            git_branch=sess.meta.git_branch,
            error=f"timed out after {spec.timeout_s}s",
        )
    except asyncio.CancelledError:
        runtime.cancel()
        raise
    finally:
        await runtime.aclose()


def auto_merge_branches(
    store: SessionStore,
    parent_id: str,
    branch_ids: Sequence[str],
    *,
    merge_mode: session_ops.MergeMode,
    summary: str | None = None,
    git_action: GitIntegrateAction | None = None,
    cleanup_worktree: bool = False,
    force_cleanup: bool = False,
    delete_branch: bool = False,
) -> tuple[session_ops.MergeResult | session_ops.MultiMergeResult | None, str]:
    if not branch_ids:
        return None, "no succeeded branches to merge"
    eff_git_action: GitIntegrateAction = git_action or "none"
    if eff_git_action != "none" and len(branch_ids) > 1:
        return (
            None,
            f"cannot auto-{eff_git_action} git changes from {len(branch_ids)} passing branches; "
            "inspect with `btr diff` and merge one explicitly",
        )
    try:
        with contextlib.ExitStack() as stack:
            target = stack.enter_context(store.open(parent_id))
            branches = [stack.enter_context(store.open_readonly(bid)) for bid in branch_ids]
            if len(branches) == 1:
                res: session_ops.MergeResult | session_ops.MultiMergeResult = session_ops.merge(
                    target,
                    branches[0],
                    mode=merge_mode,
                    summary=summary,
                    git_action=eff_git_action,
                    cleanup_worktree=cleanup_worktree,
                    force_cleanup=force_cleanup,
                    delete_branch=delete_branch,
                )
            else:
                res = session_ops.merge_many(
                    target,
                    branches,
                    mode=merge_mode,
                    summary=summary,
                )
            return res, ""
    except (SessionBusy, WorktreeError, ValueError, FileNotFoundError, OSError) as exc:
        return None, str(exc)


def integrate_branch_git_only(
    store: SessionStore,
    parent_id: str,
    branch_ids: Sequence[str],
    *,
    git_action: GitIntegrateAction,
    cleanup_worktree: bool = False,
    force_cleanup: bool = False,
    delete_branch: bool = False,
    dry_run: bool = False,
) -> tuple[StandaloneGitIntegration | None, str]:
    """Apply or git-merge a single worktree branch into *parent_id*'s repo without locking *parent_id*.

    Designed for live self-forking agents holding `session.lock` on `$BTR_SESSION_ID`: the agent already
    receives the winning branch summary via shell stdout and only needs its code changes integrated.
    """
    if git_action not in ("apply", "merge"):
        return None, f"git_action must be 'apply' or 'merge', got {git_action!r}"
    if not branch_ids:
        return None, "no succeeded branches to integrate"
    if len(branch_ids) > 1:
        return (
            None,
            f"cannot auto-{git_action} git changes from {len(branch_ids)} passing branches; "
            "inspect with `btr diff` and merge one explicitly",
        )
    bid = branch_ids[0]
    try:
        with store.open_readonly(parent_id) as target, store.open_readonly(bid) as branch:
            if not (branch.meta.worktree_path or branch.meta.git_branch):
                return None, f"branch {branch.session_id!r} has no associated git worktree/branch"
            if git_action == "apply":
                git_res = apply_worktree_patch(
                    target.workdir,
                    worktree_path=branch.meta.worktree_path,
                    base_commit=branch.meta.git_base_commit,
                    git_branch=branch.meta.git_branch,
                    repo_root=branch.meta.worktree_repo_root,
                    dry_run=dry_run,
                )
            else:
                git_res = merge_worktree_branch(
                    target.workdir,
                    worktree_path=branch.meta.worktree_path,
                    base_commit=branch.meta.git_base_commit,
                    git_branch=branch.meta.git_branch,
                    repo_root=branch.meta.worktree_repo_root,
                    dry_run=dry_run,
                )
            cleanup_res: WorktreeCleanupResult | None = None
            if cleanup_worktree and not dry_run and branch.meta.worktree_path:
                cleanup_res = remove_git_worktree(
                    branch.meta.worktree_path,
                    repo_root=branch.meta.worktree_repo_root,
                    git_branch=branch.meta.git_branch,
                    force=force_cleanup,
                    delete_branch=delete_branch,
                    home=store.home,
                )
            return (
                StandaloneGitIntegration(
                    branch_session_id=branch.session_id,
                    target_session_id=target.session_id,
                    git_result=git_res,
                    worktree_cleanup=cleanup_res,
                ),
                "",
            )
    except (WorktreeError, ValueError, FileNotFoundError, OSError) as exc:
        return None, str(exc)


async def fanout_forks(
    store: SessionStore,
    parent_id: str,
    specs: Sequence[ForkRunSpec],
    *,
    strategy: FanoutStrategy = "all",
    concurrency: int = 4,
    current_depth: int | None = None,
    max_depth: int | None = None,
    merge_mode: session_ops.MergeMode | None = None,
    merge_summary: str | None = None,
    git_action: GitIntegrateAction | None = None,
    cleanup_worktree: bool = False,
    cleanup_losers: bool = False,
    force_cleanup: bool = False,
    delete_branch: bool = False,
    provider_factory: ProviderFactory | None = None,
    shell_factory: ShellFactory | None = None,
    on_branch_event: Callable[[int, str, HarnessEvent], None] | None = None,
) -> FanoutResult:
    """Spawn N forked branches in parallel (`strategy='all'` or speculative `strategy='race'`) with optional auto-merge."""
    if not specs:
        raise ValueError("fanout requires at least one branch spec")
    if strategy not in ("all", "race"):
        raise ValueError(f"unknown fanout strategy {strategy!r} (expected 'all' or 'race')")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

    # Validate recursion depth and parent existence up-front before spawning any branch.
    next_depth, _ = check_fork_depth(current_depth=current_depth, max_depth=max_depth)
    resolved_parent = store.resolve(parent_id)
    t0 = time.monotonic()

    sem = asyncio.Semaphore(concurrency)
    active_runtimes: dict[int, SessionRuntime] = {}
    branch_sids: dict[int, str] = {}
    branch_wts: dict[int, tuple[str, str]] = {}
    results_map: dict[int, ForkRunResult] = {}

    async def _run_one(idx: int, spec: ForkRunSpec) -> ForkRunResult:
        async with sem:
            def _on_rt(rt: SessionRuntime) -> None:
                active_runtimes[idx] = rt
                branch_sids[idx] = rt.session_id
                if rt.session is not None and (rt.session.meta.worktree_path or rt.session.meta.git_branch):
                    branch_wts[idx] = (rt.session.meta.worktree_path, rt.session.meta.git_branch)

            ev_cb: Callable[[HarnessEvent], None] | None = None
            if on_branch_event is not None:
                def _cb(ev: HarnessEvent) -> None:
                    on_branch_event(idx, branch_sids.get(idx, ""), ev)

                ev_cb = _cb

            try:
                return await run_fork_headless(
                    store,
                    resolved_parent,
                    spec,
                    index=idx,
                    current_depth=current_depth,
                    max_depth=max_depth,
                    provider_factory=provider_factory,
                    shell_factory=shell_factory,
                    on_event=ev_cb,
                    on_runtime_created=_on_rt,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                wt_p, wt_b = branch_wts.get(idx, ("", ""))
                return ForkRunResult(
                    index=idx,
                    session_id=branch_sids.get(idx, ""),
                    parent_id=resolved_parent,
                    title=spec.title or f"branch-{idx + 1}",
                    prompt=spec.prompt,
                    status="error",
                    duration_s=0.0,
                    cache_shared=spec.preserve_cache,
                    readonly=spec.readonly,
                    depth=next_depth,
                    model=spec.model or "",
                    provider=spec.provider or "",
                    worktree_path=wt_p,
                    git_branch=wt_b,
                    error=str(exc),
                )
            finally:
                active_runtimes.pop(idx, None)

    tasks: dict[asyncio.Task[ForkRunResult], int] = {
        asyncio.create_task(_run_one(idx, spec)): idx for idx, spec in enumerate(specs)
    }
    winner_sid = ""

    if strategy == "all":
        done_results = await asyncio.gather(*tasks.keys(), return_exceptions=True)
        for task, item in zip(tasks.keys(), done_results, strict=True):
            idx = tasks[task]
            if isinstance(item, ForkRunResult):
                results_map[idx] = item
            else:
                spec = specs[idx]
                results_map[idx] = ForkRunResult(
                    index=idx,
                    session_id=branch_sids.get(idx, ""),
                    parent_id=resolved_parent,
                    title=spec.title or f"branch-{idx + 1}",
                    prompt=spec.prompt,
                    status="error",
                    cache_shared=spec.preserve_cache,
                    readonly=spec.readonly,
                    depth=next_depth,
                    error=str(item),
                )
    else:
        pending: set[asyncio.Task[ForkRunResult]] = set(tasks.keys())
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            won = False
            for t in done:
                idx = tasks[t]
                try:
                    res = t.result()
                except asyncio.CancelledError:
                    spec = specs[idx]
                    wt_p, wt_b = branch_wts.get(idx, ("", ""))
                    res = ForkRunResult(
                        index=idx,
                        session_id=branch_sids.get(idx, ""),
                        parent_id=resolved_parent,
                        title=spec.title or f"branch-{idx + 1}",
                        prompt=spec.prompt,
                        status="cancelled",
                        cache_shared=spec.preserve_cache,
                        readonly=spec.readonly,
                        depth=next_depth,
                        worktree_path=wt_p,
                        git_branch=wt_b,
                    )
                except Exception as exc:
                    spec = specs[idx]
                    wt_p, wt_b = branch_wts.get(idx, ("", ""))
                    res = ForkRunResult(
                        index=idx,
                        session_id=branch_sids.get(idx, ""),
                        parent_id=resolved_parent,
                        title=spec.title or f"branch-{idx + 1}",
                        prompt=spec.prompt,
                        status="error",
                        cache_shared=spec.preserve_cache,
                        readonly=spec.readonly,
                        depth=next_depth,
                        worktree_path=wt_p,
                        git_branch=wt_b,
                        error=str(exc),
                    )
                results_map[idx] = res
                if not won and res.status == "done" and (res.response.strip() or res.verify_passed is True):
                    winner_sid = res.session_id
                    won = True

            if won and pending:
                # Cancel all remaining siblings immediately and await clean teardown (locks + subprocesses).
                for rt in list(active_runtimes.values()):
                    with contextlib.suppress(Exception):
                        rt.cancel()
                for pt in pending:
                    pt.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for pt in pending:
                    idx = tasks[pt]
                    if idx not in results_map:
                        spec = specs[idx]
                        wt_p, wt_b = branch_wts.get(idx, ("", ""))
                        results_map[idx] = ForkRunResult(
                            index=idx,
                            session_id=branch_sids.get(idx, ""),
                            parent_id=resolved_parent,
                            title=spec.title or f"branch-{idx + 1}",
                            prompt=spec.prompt,
                            status="cancelled",
                            cache_shared=spec.preserve_cache,
                            readonly=spec.readonly,
                            depth=next_depth,
                            worktree_path=wt_p,
                            git_branch=wt_b,
                            error=f"cancelled after winner {winner_sid}",
                        )
                break

    ordered = tuple(results_map[i] for i in range(len(specs)))

    merge_res: session_ops.MergeResult | session_ops.MultiMergeResult | None = None
    merge_skipped = ""
    git_integration: StandaloneGitIntegration | None = None
    git_skipped = ""
    merged_ids: set[str] = set()
    if strategy == "race":
        target_candidates = [winner_sid] if winner_sid else []
    else:
        target_candidates = [r.session_id for r in ordered if r.status == "done" and r.session_id]

    if merge_mode is not None:
        merge_res, merge_skipped = auto_merge_branches(
            store,
            resolved_parent,
            target_candidates,
            merge_mode=merge_mode,
            summary=merge_summary,
            git_action=git_action,
            cleanup_worktree=cleanup_worktree,
            force_cleanup=force_cleanup,
            delete_branch=delete_branch,
        )
        if merge_res is not None:
            if isinstance(merge_res, session_ops.MultiMergeResult):
                merged_ids = {m.branch_session_id for m in merge_res.merged}
            else:
                merged_ids = {merge_res.branch_session_id}
    elif git_action in ("apply", "merge"):
        git_integration, git_skipped = integrate_branch_git_only(
            store,
            resolved_parent,
            target_candidates,
            git_action=git_action,
            cleanup_worktree=cleanup_worktree,
            force_cleanup=force_cleanup,
            delete_branch=delete_branch,
        )
        if git_integration is not None:
            merged_ids = {git_integration.branch_session_id}

    cleaned_wt: list[str] = []
    if cleanup_losers:
        for r in ordered:
            if not r.worktree_path or not r.session_id:
                continue
            is_loser = (
                (strategy == "race" and bool(winner_sid) and r.session_id != winner_sid)
                or (strategy == "all" and r.status != "done")
            )
            if not is_loser or r.session_id in merged_ids:
                continue
            with contextlib.suppress(WorktreeError, OSError):
                remove_git_worktree(
                    r.worktree_path,
                    git_branch=r.git_branch,
                    force=True,
                    delete_branch=delete_branch,
                    home=store.home,
                )
                cleaned_wt.append(r.session_id)

    return FanoutResult(
        parent_id=resolved_parent,
        strategy=strategy,
        results=ordered,
        winner_session_id=winner_sid,
        duration_s=time.monotonic() - t0,
        merged_mode=merge_mode or "",
        merge_result=merge_res,
        merge_skipped_reason=merge_skipped,
        git_integration=git_integration,
        git_skipped_reason=git_skipped,
        cleaned_worktrees=tuple(cleaned_wt),
    )


def format_fanout_summary(result: FanoutResult) -> str:
    """Format a compact multi-branch fan-out/race summary table for stdout."""
    ok_count = sum(1 for r in result.results if r.status == "done")
    header = (
        f"Fan-out ({result.strategy}) from {result.parent_id}: "
        f"{ok_count}/{len(result.results)} succeeded in {result.duration_s:.1f}s"
    )
    if result.winner_session_id:
        header += f" | winner: {result.winner_session_id}"
    lines = [header]
    for r in result.results:
        badge = "WINNER" if (result.winner_session_id and r.session_id == result.winner_session_id) else r.status.upper()
        flags: list[str] = []
        if r.cache_shared:
            flags.append("cache")
        if r.readonly:
            flags.append("ro")
        if r.git_branch:
            wt_tag = f"wt:{r.git_branch}"
            if r.git_files_changed or r.git_commits:
                wt_tag += f" ({r.git_commits}c/{r.git_files_changed}f)"
            flags.append(wt_tag)
        if r.verify_passed is True:
            flags.append(f"verify=ok {r.verify_duration_s:.1f}s")
        elif r.verify_passed is False:
            flags.append(f"verify=exit {r.verify_exit}")
        if r.model:
            flags.append(r.model)
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        sid_lbl = r.session_id or "(not-started)"
        tok_str = (
            f"in={r.input_tokens:,} (cached {r.cached_tokens:,}) out={r.output_tokens:,}"
            if (r.input_tokens or r.output_tokens)
            else ""
        )
        meta_tail = f" | {tok_str}" if tok_str else ""
        lines.append(
            f"  #{r.index + 1} [{badge}] {sid_lbl} ({r.title}){flag_str} — {r.duration_s:.1f}s{meta_tail}"
        )
        preview_src = r.response.strip() if r.response.strip() else r.error.strip()
        if preview_src:
            first_line = preview_src.splitlines()[0]
            if len(first_line) > 120:
                first_line = first_line[:117] + "..."
            lines.append(f"      {first_line}")
    if result.merge_result is not None:
        if isinstance(result.merge_result, session_ops.MultiMergeResult):
            lines.append(
                f"Auto-merged {len(result.merge_result.merged)} branch(es) into {result.parent_id} "
                f"(mode={result.merged_mode}, ~{result.merge_result.est_tokens_added:,} tok)."
            )
        else:
            lines.append(
                f"Auto-merged {result.merge_result.branch_session_id} into {result.parent_id} "
                f"(mode={result.merged_mode}, ~{result.merge_result.est_tokens_added:,} tok)."
            )
    elif result.merge_skipped_reason:
        lines.append(f"Auto-merge skipped: {result.merge_skipped_reason}")
    if result.git_integration is not None:
        gi = result.git_integration
        summary_line = gi.git_result.summary or f"{gi.git_result.action} {gi.git_result.git_branch}"
        lines.append(
            f"Git-integrated {gi.branch_session_id} into {result.parent_id} "
            f"({gi.git_result.action}): {summary_line}"
        )
        if gi.worktree_cleanup is not None and gi.worktree_cleanup.removed_worktree:
            lines.append(f"Removed winner worktree: {gi.worktree_cleanup.worktree_path}")
    elif result.git_skipped_reason:
        lines.append(f"Git integration skipped: {result.git_skipped_reason}")
    if result.cleaned_worktrees:
        lines.append(f"Cleaned up {len(result.cleaned_worktrees)} loser worktree(s): {', '.join(result.cleaned_worktrees)}")
    return "\n".join(lines)
