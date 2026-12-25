"""Headless fork-and-run and parallel fan-out/fan-in (including speculative race) orchestration."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from . import session_ops
from .events import HarnessEvent, RunFinishedEvent
from .memory import MemoryReader, MemoryStore
from .protocols import Provider, ShellExecutor
from .readonly_shell import ReadOnlyShellExecutor
from .registry import ProviderFactory, create_provider
from .runtime import SessionRuntime
from .session import Session, SessionBusy, SessionStore
from .shell import build_shell_env, current_fork_depth, resolve_max_fork_depth
from .types import EventType, ProviderKind
from .worktree import (
    GitIntegrateAction,
    GitIntegrateResult,
    WorktreeCleanupResult,
    WorktreeError,
    WorktreeInfo,
    apply_worktree_patch,
    create_git_worktree,
    inspect_git_branch,
    merge_worktree_branch,
    remove_git_worktree,
)

__all__ = [
    "FanoutResult", "FanoutStrategy", "ForkRunResult", "ForkRunSpec", "RecursionDepthError",
    "StandaloneGitIntegration", "auto_merge_branches", "check_fork_depth", "fanout_forks",
    "format_fanout_summary", "integrate_branch_git_only", "run_fork_headless",
]

type FanoutStrategy = Literal["all", "race"]
type ShellFactory = Callable[[Session, ForkRunSpec], ShellExecutor]


class RecursionDepthError(RuntimeError):
    """Raised when nested headless fork spawning would exceed `BTR_MAX_DEPTH`."""


@dataclass(slots=True, frozen=True, kw_only=True)
class ForkRunSpec:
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
        d = dataclasses.asdict(self)
        d["duration_s"] = round(self.duration_s, 3)
        if not (self.worktree_path or self.git_branch):
            for k in ("worktree_path", "git_branch", "git_commits", "git_dirty_files", "git_files_changed"):
                d.pop(k, None)
        if self.verify_passed is None and self.verify_exit is None:
            for k in ("verify_passed", "verify_exit", "verify_duration_s", "verify_output"):
                d.pop(k, None)
        else:
            d["verify_duration_s"] = round(self.verify_duration_s, 3)
            if not self.verify_output:
                d.pop("verify_output", None)
        return d


@dataclass(slots=True, frozen=True, kw_only=True)
class StandaloneGitIntegration:
    branch_session_id: str
    target_session_id: str
    git_result: GitIntegrateResult
    worktree_cleanup: WorktreeCleanupResult | None = None

    def to_dict(self) -> dict[str, Any]:
        g = self.git_result
        d: dict[str, Any] = {
            "branch_session_id": self.branch_session_id, "target_session_id": self.target_session_id,
            "action": g.action, "target_repo_root": g.target_repo_root, "git_branch": g.git_branch,
            "commits_merged": g.commits_merged, "files_changed": list(g.files_changed),
            "insertions": g.insertions, "deletions": g.deletions, "dry_run": g.dry_run, "summary": g.summary,
        }
        if self.worktree_cleanup is not None:
            d["worktree_cleanup"] = dataclasses.asdict(self.worktree_cleanup)
        return d


@dataclass(slots=True, frozen=True, kw_only=True)
class FanoutResult:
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


def check_fork_depth(*, current_depth: int | None = None, max_depth: int | None = None, env: Mapping[str, str] | None = None) -> tuple[int, int]:
    cur = current_fork_depth(env) if current_depth is None else max(0, int(current_depth))
    limit = resolve_max_fork_depth(max_depth, env=env)
    if cur >= limit:
        raise RecursionDepthError(f"fork recursion guard triggered: current BTR_DEPTH={cur} >= max_depth={limit} (increase --max-depth / BTR_MAX_DEPTH to allow deeper nesting)")
    return cur + 1, limit


def _apply_spec_config_overrides(session: Session, spec: ForkRunSpec) -> ProviderFactory | None:
    updates: dict[str, Any] = {}
    custom_factory: ProviderFactory | None = None
    if spec.model is not None:
        m = spec.model.strip()
        updates["model"] = None if (not m or m.lower() in ("default", "none")) else m
    if spec.reasoning_effort is not None:
        updates["reasoning_effort"] = spec.reasoning_effort
    if spec.max_turns is not None:
        if spec.max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {spec.max_turns}")
        updates["max_turns"] = spec.max_turns
    if spec.provider is not None:
        raw = spec.provider.strip()
        try:
            updates["provider"] = ProviderKind(raw)
        except ValueError:
            custom_factory = lambda *, home, config, shell_name: create_provider(raw, home=home, config=config, shell_name=shell_name)  # noqa: E731
    if updates:
        session.update_config(**updates)
        if "model" in updates:
            session.update_meta(model=updates["model"] or "")
    return custom_factory


def _update_boundary_shell(session: Session, shell_name: str) -> None:
    origin_shell, bounds = session.meta.cache_origin_shell, session.meta.fork_boundaries
    if origin_shell and bounds and shell_name != origin_shell and bounds[-1].session_id == session.session_id and bounds[-1].shell != shell_name:
        session.update_meta(fork_boundaries=(*bounds[:-1], replace(bounds[-1], shell=shell_name)))


async def _run_turn_to_completion(runtime: SessionRuntime, prompt: str, on_event: Callable[[HarnessEvent], None] | None) -> RunFinishedEvent:
    finished: RunFinishedEvent | None = None
    async for ev in runtime.run_turn(prompt):
        if on_event is not None:
            on_event(ev)
        if isinstance(ev, RunFinishedEvent):
            finished = ev
    return finished or RunFinishedEvent(status="error", response="turn ended without completion event", turns=0, tool_calls=0, transcript_edits=0)


def _stub_result(idx: int, spec: ForkRunSpec, *, session_id: str, parent_id: str, status: str, depth: int, worktree_path: str = "", git_branch: str = "", error: str = "") -> ForkRunResult:
    return ForkRunResult(
        index=idx, session_id=session_id, parent_id=parent_id, title=spec.title or f"branch-{idx + 1}",
        prompt=spec.prompt, status=status, cache_shared=spec.preserve_cache, readonly=spec.readonly, depth=depth,
        model=spec.model or "", provider=spec.provider or "", worktree_path=worktree_path, git_branch=git_branch, error=error,
    )


async def run_fork_headless(
    store: SessionStore, parent_id: str, spec: ForkRunSpec, *,
    index: int = 0, current_depth: int | None = None, max_depth: int | None = None,
    provider_factory: ProviderFactory | None = None, provider: Provider | None = None,
    shell: ShellExecutor | None = None, shell_factory: ShellFactory | None = None,
    on_event: Callable[[HarnessEvent], None] | None = None, on_runtime_created: Callable[[SessionRuntime], None] | None = None,
) -> ForkRunResult:
    if not spec.prompt.strip():
        raise ValueError("fork run prompt cannot be empty")
    next_depth, resolved_max_depth = check_fork_depth(current_depth=current_depth, max_depth=max_depth)
    t0 = time.monotonic()
    resolved_parent = store.resolve(parent_id)
    with store.open_readonly(resolved_parent) as parent_sess:
        wt_info: WorktreeInfo | None = None
        if spec.worktree:
            if spec.workdir is not None:
                raise ValueError("cannot specify both explicit workdir and worktree=True")
            fork_title = (spec.title or "").strip() or f"{parent_sess.meta.title or parent_sess.session_id} (fork)"
            wt_info = await asyncio.to_thread(create_git_worktree, parent_sess.workdir, home=store.home, label=fork_title, branch_name=spec.worktree_branch, worktree_path=Path(spec.worktree_path) if spec.worktree_path is not None else None, copy_dirty=spec.copy_dirty)
        forked = session_ops.fork(store, parent_sess, title=spec.title, preserve_cache=spec.preserve_cache, workdir=spec.workdir, worktree=spec.worktree, worktree_branch=spec.worktree_branch, worktree_path=spec.worktree_path, copy_dirty=spec.copy_dirty, precreated_worktree=wt_info)

    runtime: SessionRuntime | None = None
    try:
        custom_factory = _apply_spec_config_overrides(forked, spec)
        resolved_shell = shell or (shell_factory(forked, spec) if shell_factory is not None else (ReadOnlyShellExecutor(home=store.home, session_dir=forked.session_dir, sandbox=spec.sandbox, allow_network=spec.allow_network) if spec.readonly else None))
        if resolved_shell is not None:
            _update_boundary_shell(forked, resolved_shell.shell_name)
        child_env = {"BTR_DEPTH": str(next_depth), "BTR_MAX_DEPTH": str(resolved_max_depth)}
        runtime = SessionRuntime.from_session(store=store, session=forked, shell=resolved_shell, provider_factory=provider_factory or custom_factory, provider=provider, resumed=False, extra_env=child_env)
    except BaseException as exc:
        if runtime is None:
            wt_p, wt_r, wt_b = forked.meta.worktree_path, forked.meta.worktree_repo_root, forked.meta.git_branch
            forked.close()
            if wt_p:
                with contextlib.suppress(Exception):
                    if isinstance(exc, asyncio.CancelledError):
                        remove_git_worktree(wt_p, repo_root=wt_r, git_branch=wt_b, force=True, delete_branch=True, home=store.home)
                    else:
                        await asyncio.to_thread(remove_git_worktree, wt_p, repo_root=wt_r, git_branch=wt_b, force=True, delete_branch=True, home=store.home)
        raise

    if on_runtime_created is not None:
        on_runtime_created(runtime)
    sid, pid, title = runtime.session_id, runtime.parent_id or resolved_parent, runtime.title
    cache_shared, is_ro = bool(forked.meta.cache_origin_session_id), bool(spec.readonly or getattr(runtime.shell, "is_readonly", False))
    base_in, base_cached, base_out = forked.meta.input_tokens, forked.meta.cached_tokens, forked.meta.output_tokens

    try:
        coro = _run_turn_to_completion(runtime, spec.prompt, on_event)
        finished = await (asyncio.wait_for(coro, timeout=spec.timeout_s) if (spec.timeout_s and spec.timeout_s > 0) else coro)
        sess = runtime.session or forked
        git_commits = git_dirty = git_files = 0
        if sess.meta.worktree_path or sess.meta.git_branch:
            gd = await asyncio.to_thread(inspect_git_branch, sess.meta.worktree_path, base_commit=sess.meta.git_base_commit, base_tree=sess.meta.git_base_tree, git_branch=sess.meta.git_branch, repo_root=sess.meta.worktree_repo_root)
            if not gd.error:
                git_commits, git_dirty, git_files = gd.commits_ahead, gd.dirty_files, len(gd.files_changed)

        final_status, final_error = finished.status, ("" if finished.status == "done" else (finished.response if finished.status == "error" else ""))
        verify_exit: int | None = None
        verify_passed: bool | None = None
        verify_output, verify_dur = "", 0.0
        if finished.status == "done" and spec.verify_cmd and spec.verify_cmd.strip():
            v_env = build_shell_env(home=sess.home, memory_db=sess.db_path, session_dir=sess.session_dir, session_id=sess.session_id, transcript_path=sess.transcript.path, parent_session_id=sess.meta.parent_id or None, extra_env=child_env)
            vres = await runtime.shell.run(spec.verify_cmd, cwd=sess.workdir, timeout_s=max(1, int(spec.verify_timeout_s)), out_file=sess.out_dir / "verify.txt", env=v_env, max_chars=4000)
            verify_exit, verify_passed, verify_dur, verify_output = vres.exit_code, vres.exit_code == 0, vres.duration_s, vres.shown_output.strip()[:2000]
            if not verify_passed:
                final_status, final_error = "verify_failed", f"verification command exited {verify_exit}"

        return ForkRunResult(
            index=index, session_id=sid, parent_id=pid, title=sess.meta.title or title, prompt=spec.prompt,
            status=final_status, response=finished.response, turns=finished.turns, tool_calls=finished.tool_calls,
            input_tokens=max(0, sess.meta.input_tokens - base_in), cached_tokens=max(0, sess.meta.cached_tokens - base_cached),
            output_tokens=max(0, sess.meta.output_tokens - base_out), duration_s=time.monotonic() - t0,
            cache_shared=cache_shared, readonly=is_ro, depth=next_depth, model=sess.meta.model or (sess.config.model or ""),
            provider=runtime.provider.name, worktree_path=sess.meta.worktree_path, git_branch=sess.meta.git_branch,
            git_commits=git_commits, git_dirty_files=git_dirty, git_files_changed=git_files,
            verify_exit=verify_exit, verify_passed=verify_passed, verify_output=verify_output, verify_duration_s=verify_dur, error=final_error,
        )
    except TimeoutError:
        runtime.cancel()
        sess = runtime.session or forked
        return ForkRunResult(
            index=index, session_id=sid, parent_id=pid, title=sess.meta.title or title, prompt=spec.prompt,
            status="timeout", turns=sess.meta.turn, tool_calls=sess.meta.tool_calls,
            input_tokens=max(0, sess.meta.input_tokens - base_in), cached_tokens=max(0, sess.meta.cached_tokens - base_cached),
            output_tokens=max(0, sess.meta.output_tokens - base_out), duration_s=time.monotonic() - t0,
            cache_shared=cache_shared, readonly=is_ro, depth=next_depth, model=sess.meta.model or (sess.config.model or ""),
            provider=runtime.provider.name, worktree_path=sess.meta.worktree_path, git_branch=sess.meta.git_branch,
            error=f"timed out after {spec.timeout_s}s",
        )
    except asyncio.CancelledError:
        runtime.cancel()
        raise
    finally:
        await runtime.aclose()


def auto_merge_branches(
    store: SessionStore, parent_id: str, branch_ids: Sequence[str], *,
    merge_mode: session_ops.MergeMode, summary: str | None = None, git_action: GitIntegrateAction | None = None,
    cleanup_worktree: bool = False, force_cleanup: bool = False, delete_branch: bool = False,
) -> tuple[session_ops.MergeResult | session_ops.MultiMergeResult | None, str]:
    if not branch_ids:
        return None, "no succeeded branches to merge"
    eff_git: GitIntegrateAction = git_action or "none"
    if eff_git != "none" and len(branch_ids) > 1:
        return None, f"cannot auto-{eff_git} git changes from {len(branch_ids)} passing branches; inspect with `btr diff` and merge one explicitly"
    try:
        with contextlib.ExitStack() as stack:
            target = stack.enter_context(store.open(parent_id))
            branches = [stack.enter_context(store.open_readonly(bid)) for bid in branch_ids]
            res: session_ops.MergeResult | session_ops.MultiMergeResult = (
                session_ops.merge(target, branches[0], mode=merge_mode, summary=summary, git_action=eff_git, cleanup_worktree=cleanup_worktree, force_cleanup=force_cleanup, delete_branch=delete_branch)
                if len(branches) == 1
                else session_ops.merge_many(target, branches, mode=merge_mode, summary=summary)
            )
            return res, ""
    except (SessionBusy, WorktreeError, ValueError, FileNotFoundError, OSError) as exc:
        return None, str(exc)


def _find_prior_applied_tree(store: SessionStore, target: Session, branch_id: str) -> str:
    if hit := next((c.last_applied_tree for c in target.meta.merged_branches if c.branch_session_id == branch_id and c.last_applied_tree), ""):
        return hit
    if not store.db_path.is_file():
        return ""
    try:
        with MemoryReader(store.db_path) as reader:
            return reader.latest_merge_applied_tree(target.session_id, branch_id)
    except (FileNotFoundError, sqlite3.Error, OSError):
        return ""


def _record_git_only_merge_event(store: SessionStore, *, target_session_id: str, branch_session_id: str, git_res: GitIntegrateResult) -> None:
    payload: dict[str, Any] = {
        "target_session_id": target_session_id, "branch_session_id": branch_session_id,
        "mode": f"git-{git_res.action}", "git_only": True, "git_action": git_res.action,
        "git_branch": git_res.git_branch, "git_summary": git_res.summary, "merged_items": 0,
        **({"applied_tree": git_res.applied_tree} if git_res.applied_tree else {}),
    }
    content = f"Git-only {git_res.action} from branch {branch_session_id}: {git_res.summary}"
    if store._shared_store is not None:
        store._shared_store.append_live_event(target_session_id, source="btr", event_type=EventType.SESSION_MERGE.value, role="harness", content=content, payload=payload)
    else:
        with MemoryStore(store.db_path) as mem:
            mem.append_live_event(target_session_id, source="btr", event_type=EventType.SESSION_MERGE.value, role="harness", content=content, payload=payload)


def integrate_branch_git_only(
    store: SessionStore, parent_id: str, branch_ids: Sequence[str], *,
    git_action: GitIntegrateAction, cleanup_worktree: bool = False, force_cleanup: bool = False,
    delete_branch: bool = False, dry_run: bool = False,
) -> tuple[StandaloneGitIntegration | None, str]:
    if git_action not in ("apply", "merge"):
        return None, f"git_action must be 'apply' or 'merge', got {git_action!r}"
    if not branch_ids:
        return None, "no succeeded branches to integrate"
    if len(branch_ids) > 1:
        return None, f"cannot auto-{git_action} git changes from {len(branch_ids)} passing branches; inspect with `btr diff` and merge one explicitly"
    try:
        with store.open_readonly(parent_id) as target, store.open_readonly(branch_ids[0]) as branch:
            if not (branch.meta.worktree_path or branch.meta.git_branch):
                return None, f"branch {branch.session_id!r} has no associated git worktree/branch"
            if git_action == "apply":
                git_res = apply_worktree_patch(target.workdir, worktree_path=branch.meta.worktree_path, base_commit=branch.meta.git_base_commit, base_tree=branch.meta.git_base_tree, last_applied_tree=_find_prior_applied_tree(store, target, branch.session_id), git_branch=branch.meta.git_branch, repo_root=branch.meta.worktree_repo_root, dry_run=dry_run)
            else:
                git_res = merge_worktree_branch(target.workdir, worktree_path=branch.meta.worktree_path, base_commit=branch.meta.git_base_commit, git_branch=branch.meta.git_branch, repo_root=branch.meta.worktree_repo_root, dry_run=dry_run)
            if not dry_run:
                with contextlib.suppress(sqlite3.Error, OSError):
                    _record_git_only_merge_event(store, target_session_id=target.session_id, branch_session_id=branch.session_id, git_res=git_res)
            cleanup_res: WorktreeCleanupResult | None = None
            if cleanup_worktree and not dry_run and branch.meta.worktree_path:
                try:
                    cleanup_res = remove_git_worktree(branch.meta.worktree_path, repo_root=branch.meta.worktree_repo_root, git_branch=branch.meta.git_branch, force=bool(force_cleanup or git_action == "apply"), delete_branch=delete_branch, home=store.home)
                except WorktreeError as exc:
                    cleanup_res = WorktreeCleanupResult(worktree_path=branch.meta.worktree_path, git_branch=branch.meta.git_branch, removed_worktree=False, deleted_branch=False, note=f"warning: post-integration worktree cleanup failed: {exc}")
            return StandaloneGitIntegration(branch_session_id=branch.session_id, target_session_id=target.session_id, git_result=git_res, worktree_cleanup=cleanup_res), ""
    except (WorktreeError, ValueError, FileNotFoundError, OSError) as exc:
        return None, str(exc)


async def fanout_forks(
    store: SessionStore, parent_id: str, specs: Sequence[ForkRunSpec], *,
    strategy: FanoutStrategy = "all", concurrency: int = 4, current_depth: int | None = None,
    max_depth: int | None = None, merge_mode: session_ops.MergeMode | None = None,
    merge_summary: str | None = None, git_action: GitIntegrateAction | None = None,
    cleanup_worktree: bool = False, cleanup_losers: bool = False, force_cleanup: bool = False,
    delete_branch: bool = False, provider_factory: ProviderFactory | None = None,
    shell_factory: ShellFactory | None = None, on_branch_event: Callable[[int, str, HarnessEvent], None] | None = None,
) -> FanoutResult:
    if not specs:
        raise ValueError("fanout requires at least one branch spec")
    if strategy not in ("all", "race"):
        raise ValueError(f"unknown fanout strategy {strategy!r} (expected 'all' or 'race')")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

    next_depth, _ = check_fork_depth(current_depth=current_depth, max_depth=max_depth)
    resolved_parent, t0 = store.resolve(parent_id), time.monotonic()
    sem = asyncio.Semaphore(concurrency)
    active_rts: dict[int, SessionRuntime] = {}
    branch_sids: dict[int, str] = {}
    branch_wts: dict[int, tuple[str, str]] = {}
    results_map: dict[int, ForkRunResult] = {}

    def _fallback(idx: int, status: str, err: str = "") -> ForkRunResult:
        wt_p, wt_b = branch_wts.get(idx, ("", ""))
        return _stub_result(idx, specs[idx], session_id=branch_sids.get(idx, ""), parent_id=resolved_parent, status=status, depth=next_depth, worktree_path=wt_p, git_branch=wt_b, error=err)

    async def _run_one(idx: int, spec: ForkRunSpec) -> ForkRunResult:
        async with sem:
            def _on_rt(rt: SessionRuntime) -> None:
                active_rts[idx], branch_sids[idx] = rt, rt.session_id
                if rt.session is not None and (rt.session.meta.worktree_path or rt.session.meta.git_branch):
                    branch_wts[idx] = (rt.session.meta.worktree_path, rt.session.meta.git_branch)

            ev_cb = (lambda ev: on_branch_event(idx, branch_sids.get(idx, ""), ev)) if on_branch_event is not None else None
            try:
                return await run_fork_headless(store, resolved_parent, spec, index=idx, current_depth=current_depth, max_depth=max_depth, provider_factory=provider_factory, shell_factory=shell_factory, on_event=ev_cb, on_runtime_created=_on_rt)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                return _fallback(idx, "error", str(exc))
            finally:
                active_rts.pop(idx, None)

    tasks: dict[asyncio.Task[ForkRunResult], int] = {asyncio.create_task(_run_one(i, s)): i for i, s in enumerate(specs)}
    winner_sid = ""
    if strategy == "all":
        for task, item in zip(tasks, await asyncio.gather(*tasks, return_exceptions=True), strict=True):
            idx = tasks[task]
            results_map[idx] = item if isinstance(item, ForkRunResult) else _fallback(idx, "error", str(item))
    else:
        pending = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            won = False
            for t in done:
                idx = tasks[t]
                try:
                    res = t.result()
                except asyncio.CancelledError:
                    res = _fallback(idx, "cancelled")
                except Exception as exc:
                    res = _fallback(idx, "error", str(exc))
                results_map[idx] = res
                if not won and res.status == "done" and (res.response.strip() or res.verify_passed is True):
                    winner_sid, won = res.session_id, True
            if won and pending:
                for rt in list(active_rts.values()):
                    with contextlib.suppress(Exception):
                        rt.cancel()
                for pt in pending:
                    pt.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for pt in pending:
                    if (idx := tasks[pt]) not in results_map:
                        results_map[idx] = _fallback(idx, "cancelled", f"cancelled after winner {winner_sid}")
                break

    ordered = tuple(results_map[i] for i in range(len(specs)))
    candidates = ([winner_sid] if winner_sid else []) if strategy == "race" else [r.session_id for r in ordered if r.status == "done" and r.session_id]
    merge_res: session_ops.MergeResult | session_ops.MultiMergeResult | None = None
    merge_skipped, git_int, git_skipped = "", None, ""
    merged_ids: set[str] = set()

    async def _call_io[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        return await asyncio.to_thread(fn, *args, **kwargs) if store._shared_store is None else fn(*args, **kwargs)

    if merge_mode is not None:
        merge_res, merge_skipped = await _call_io(auto_merge_branches, store, resolved_parent, candidates, merge_mode=merge_mode, summary=merge_summary, git_action=git_action, cleanup_worktree=cleanup_worktree, force_cleanup=force_cleanup, delete_branch=delete_branch)
        if merge_res is not None:
            merged_ids = {m.branch_session_id for m in merge_res.merged} if isinstance(merge_res, session_ops.MultiMergeResult) else {merge_res.branch_session_id}
    elif git_action in ("apply", "merge"):
        git_int, git_skipped = await _call_io(integrate_branch_git_only, store, resolved_parent, candidates, git_action=git_action, cleanup_worktree=cleanup_worktree, force_cleanup=force_cleanup, delete_branch=delete_branch)
        if git_int is not None:
            merged_ids = {git_int.branch_session_id}

    cleaned_wt: list[str] = []
    if cleanup_losers:
        for r in ordered:
            is_loser = (r.session_id != winner_sid) if strategy == "race" else (r.status != "done")
            if r.worktree_path and r.session_id and is_loser and r.session_id not in merged_ids:
                with contextlib.suppress(WorktreeError, OSError):
                    await asyncio.to_thread(remove_git_worktree, r.worktree_path, git_branch=r.git_branch, force=True, delete_branch=delete_branch, home=store.home)
                    cleaned_wt.append(r.session_id)

    return FanoutResult(parent_id=resolved_parent, strategy=strategy, results=ordered, winner_session_id=winner_sid, duration_s=time.monotonic() - t0, merged_mode=merge_mode or "", merge_result=merge_res, merge_skipped_reason=merge_skipped, git_integration=git_int, git_skipped_reason=git_skipped, cleaned_worktrees=tuple(cleaned_wt))


def format_fanout_summary(result: FanoutResult) -> str:
    ok_count = sum(r.status == "done" for r in result.results)
    lines = [f"Fan-out ({result.strategy}) from {result.parent_id}: {ok_count}/{len(result.results)} succeeded in {result.duration_s:.1f}s" + (f" | winner: {result.winner_session_id}" if result.winner_session_id else "")]
    for r in result.results:
        badge = "WINNER" if (result.winner_session_id and r.session_id == result.winner_session_id) else r.status.upper()
        wt_tag = (f"wt:{r.git_branch}" + (f" ({r.git_commits}c/{r.git_files_changed}f)" if (r.git_files_changed or r.git_commits) else "")) if r.git_branch else ""
        flags = [*(["cache"] if r.cache_shared else []), *(["ro"] if r.readonly else []), *([wt_tag] if wt_tag else []), *([f"verify=ok {r.verify_duration_s:.1f}s"] if r.verify_passed is True else ([f"verify=exit {r.verify_exit}"] if r.verify_passed is False else [])), *([r.model] if r.model else [])]
        tok_str = f" | in={r.input_tokens:,} (cached {r.cached_tokens:,}) out={r.output_tokens:,}" if (r.input_tokens or r.output_tokens) else ""
        lines.append(f"  #{r.index + 1} [{badge}] {r.session_id or '(not-started)'} ({r.title}){f' [{', '.join(flags)}]' if flags else ''} — {r.duration_s:.1f}s{tok_str}")
        if src := (r.response.strip() or r.error.strip()):
            first = src.splitlines()[0]
            lines.append(f"      {first if len(first) <= 120 else first[:117] + '...'}")
    if (mr := result.merge_result) is not None:
        what = f"{len(mr.merged)} branch(es)" if isinstance(mr, session_ops.MultiMergeResult) else mr.branch_session_id
        lines.append(f"Auto-merged {what} into {result.parent_id} (mode={result.merged_mode}, ~{mr.est_tokens_added:,} tok).")
    elif result.merge_skipped_reason:
        lines.append(f"Auto-merge skipped: {result.merge_skipped_reason}")
    if (gi := result.git_integration) is not None:
        lines.append(f"Git-integrated {gi.branch_session_id} into {result.parent_id} ({gi.git_result.action}): {gi.git_result.summary or f'{gi.git_result.action} {gi.git_result.git_branch}'}")
        if gi.worktree_cleanup is not None and gi.worktree_cleanup.removed_worktree:
            lines.append(f"Removed winner worktree: {gi.worktree_cleanup.worktree_path}")
    elif result.git_skipped_reason:
        lines.append(f"Git integration skipped: {result.git_skipped_reason}")
    if result.cleaned_worktrees:
        lines.append(f"Cleaned up {len(result.cleaned_worktrees)} loser worktree(s): {', '.join(result.cleaned_worktrees)}")
    return "\n".join(lines)
