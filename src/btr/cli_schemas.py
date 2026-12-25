"""Single-source-of-truth declarative Pydantic v2 + `cyclopts` option schemas shared by CLI, REPL, and ACP."""
from __future__ import annotations

import shlex
import sys
from collections.abc import Callable
from typing import Annotated, Any, Literal

import cyclopts
from cyclopts import Parameter, validators
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

__all__ = [
    "DEFAULT_BRANCH_EXEC_OPTS",
    "DEFAULT_MERGE_OPTS",
    "DEFAULT_TREE_OPTS",
    "BranchExecOpts",
    "DiffArgs",
    "ExportArgs",
    "ForkArgs",
    "GitIntegrateAction",
    "MergeArgs",
    "MergeMode",
    "MergeOpts",
    "ReasoningEffort",
    "TreeOpts",
    "parse_diff_args",
    "parse_export_args",
    "parse_fork_args",
    "parse_merge_args",
    "parse_tree_args",
    "run_cli_app",
]

type MergeMode = Literal["squash", "pruned", "replay"]
type GitIntegrateAction = Literal["none", "apply", "merge"]
type ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
type MergeModeOrFlag = Literal["squash", "pruned", "replay"] | bool | None

MERGE_USAGE = (
    'Usage: /merge <branch_id...> [--mode squash|pruned|replay | --pruned | --replay] '
    '[--summary "..."] [--items SPEC] [--git-apply | --git-merge] '
    '[--cleanup-worktree [--force-cleanup] [--delete-branch]] [--force] [--dry-run]'
)
DIFF_USAGE = "Usage: /diff <branch_id> [--force]"
FORK_USAGE = "Usage: /fork [title] [--worktree [-b BRANCH] [--copy-dirty]] [--no-cache]"
TREE_USAGE = "Usage: /tree [--all] [--limit N]"
EXPORT_USAGE = "Usage: /export [path.md] [--full]"


def _split_slash_tokens(rest: str, *, fallback_split: bool = False) -> list[str]:
    stripped = rest.strip()
    if not stripped:
        return []
    try:
        return shlex.split(stripped)
    except ValueError:
        if fallback_split:
            return stripped.split()
        raise


def _invoke_slash(fn: Callable[..., Any], tokens: list[str], usage: str) -> Any:
    app = cyclopts.App(help_on_error=False, exit_on_error=False, result_action="return_value")
    app.default(fn)
    try:
        return app(tokens, exit_on_error=False, result_action="return_value")
    except (cyclopts.CycloptsError, ValueError) as exc:
        msg = str(exc)
        raise ValueError(msg if msg.startswith("Usage:") else f"{usage} ({msg})") from exc


def run_cli_app(app: cyclopts.App, argv: list[str], *, prog: str) -> int:
    """Execute a `cyclopts.App`, translating parse errors to stderr + `SystemExit(2)` like `argparse`."""
    try:
        res = app(argv, exit_on_error=False, result_action="return_value")
        return int(res) if isinstance(res, int) else 0
    except cyclopts.CycloptsError as exc:
        print(f"{prog}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except SystemExit:
        raise


class ExportArgs(BaseModel):
    model_config = ConfigDict(frozen=True)

    explicit_path: str | None = None
    include_tools: bool = False


class ForkArgs(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str | None = None
    preserve_cache: bool = True
    worktree: bool = False
    worktree_branch: str | None = None
    copy_dirty: bool = False


class DiffArgs(BaseModel):
    model_config = ConfigDict(frozen=True)

    branch_query: str
    force: bool = False


class TreeOpts(BaseModel):
    model_config = ConfigDict(frozen=True)

    show_all: Annotated[bool, Parameter(name="--all", negative="")] = False
    limit: Annotated[int, Parameter(validator=validators.Number(gte=1))] = 200


class MergeOpts(BaseModel):
    """Shared merge options flattened into both REPL `/merge` and CLI `btr merge`."""

    model_config = ConfigDict(frozen=True)

    mode: MergeMode | None = None
    squash: Annotated[bool, Parameter(negative="")] = False
    pruned: Annotated[bool, Parameter(negative="")] = False
    replay: Annotated[bool, Parameter(negative="")] = False
    summary: str | None = None
    items_spec: Annotated[str | None, Parameter(name="--items")] = None
    force: Annotated[bool, Parameter(negative="")] = False
    dry_run: Annotated[bool, Parameter(name="--dry-run", negative="")] = False
    git_apply: Annotated[bool, Parameter(name="--git-apply", negative="")] = False
    git_merge: Annotated[bool, Parameter(name="--git-merge", negative="")] = False
    cleanup_worktree: Annotated[bool, Parameter(name="--cleanup-worktree", negative="")] = False
    force_cleanup: Annotated[bool, Parameter(name="--force-cleanup", negative="")] = False
    delete_branch: Annotated[bool, Parameter(name="--delete-branch", negative="")] = False

    @field_validator("mode", mode="before")
    @classmethod
    def _norm_mode(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v

    @model_validator(mode="after")
    def _check_conflicts(self) -> MergeOpts:
        modes = [m for m, on in (("squash", self.squash), ("pruned", self.pruned), ("replay", self.replay)) if on]
        if self.mode is not None:
            modes.append(self.mode)
        if len(set(modes)) > 1:
            raise ValueError(f"conflicting merge modes: {', '.join(sorted(set(modes)))}")
        if self.git_apply and self.git_merge:
            raise ValueError("cannot combine --git-apply and --git-merge")
        return self

    @property
    def resolved_mode(self) -> MergeMode:
        if self.mode is not None:
            return self.mode
        return "replay" if self.replay else ("pruned" if self.pruned else "squash")

    @property
    def git_action(self) -> GitIntegrateAction:
        return "apply" if self.git_apply else ("merge" if self.git_merge else "none")

    @property
    def effective_cleanup_worktree(self) -> bool:
        return bool(self.cleanup_worktree or self.force_cleanup or self.delete_branch)


class MergeArgs(BaseModel):
    model_config = ConfigDict(frozen=True)

    branch_query: str
    branch_queries: tuple[str, ...] = ()
    replay: bool = False
    mode: MergeMode = "squash"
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


class BranchExecOpts(BaseModel):
    """Shared isolation, provider/model, verification, and integration flags for `btr fork` & `btr fanout`."""

    model_config = ConfigDict(frozen=True)

    no_cache: Annotated[bool, Parameter(name="--no-cache", negative="")] = False
    workdir: str | None = None
    worktree: Annotated[bool, Parameter(name=["-w", "--worktree"], negative="")] = False
    copy_dirty: Annotated[bool, Parameter(name="--copy-dirty", negative="")] = False
    readonly: Annotated[bool, Parameter(negative="")] = False
    sandbox: Literal["auto", "seatbelt", "bwrap", "none"] = "auto"
    allow_network: Annotated[bool, Parameter(name="--allow-network", negative="")] = False
    provider: str | None = None
    model: str | None = None
    reasoning_effort: Annotated[ReasoningEffort | None, Parameter(name="--reasoning-effort")] = None
    max_turns: Annotated[int | None, Parameter(name="--max-turns")] = None
    timeout: float | None = None
    max_depth: Annotated[int | None, Parameter(name="--max-depth")] = None
    merge: Annotated[MergeModeOrFlag, Parameter(negative="")] = None
    merge_summary: Annotated[str | None, Parameter(name="--merge-summary")] = None
    verify: str | None = None
    verify_timeout: Annotated[float, Parameter(name="--verify-timeout")] = 120.0
    git_apply: Annotated[bool, Parameter(name="--git-apply", negative="")] = False
    git_merge: Annotated[bool, Parameter(name="--git-merge", negative="")] = False
    cleanup_worktree: Annotated[bool, Parameter(name="--cleanup-worktree", negative="")] = False
    delete_branch: Annotated[bool, Parameter(name="--delete-branch", negative="")] = False
    quiet: Annotated[bool, Parameter(negative="")] = False
    as_json: Annotated[bool, Parameter(name="--json", negative="")] = False
    home: str | None = None

    @property
    def resolved_merge_mode(self) -> MergeMode | None:
        if self.merge is True:
            return "squash"
        if self.merge in ("squash", "pruned", "replay"):
            return self.merge
        return None

    @property
    def resolved_git_action(self) -> GitIntegrateAction | None:
        if self.git_apply and self.git_merge:
            raise ValueError("--git-apply and --git-merge are mutually exclusive")
        return "apply" if self.git_apply else ("merge" if self.git_merge else None)


DEFAULT_TREE_OPTS = TreeOpts()
DEFAULT_MERGE_OPTS = MergeOpts()
DEFAULT_BRANCH_EXEC_OPTS = BranchExecOpts()


def parse_export_args(rest: str) -> ExportArgs:
    def _cmd(
        explicit_path: str | None = None,
        *,
        full: Annotated[bool, Parameter(name="--full", negative="")] = False,
    ) -> ExportArgs:
        return ExportArgs(explicit_path=explicit_path, include_tools=full)

    return _invoke_slash(_cmd, _split_slash_tokens(rest), EXPORT_USAGE)


def parse_fork_args(rest: str) -> ForkArgs:
    tokens = _split_slash_tokens(rest, fallback_split=True)
    if not tokens:
        return ForkArgs()

    def _cmd(
        *title_parts: str,
        no_cache: Annotated[bool, Parameter(name=["--no-cache", "--fresh-cache"], negative="")] = False,
        cache: Annotated[bool, Parameter(name="--cache", negative="")] = False,
        worktree: Annotated[bool, Parameter(name=["--worktree", "-w"], negative="")] = False,
        worktree_branch: Annotated[str | None, Parameter(name=["--branch", "--worktree-branch", "-b"])] = None,
        copy_dirty: Annotated[bool, Parameter(name="--copy-dirty", negative="")] = False,
    ) -> ForkArgs:
        preserve = True if (cache and not no_cache) else (not no_cache)
        return ForkArgs(
            title=" ".join(title_parts).strip() or None,
            preserve_cache=preserve,
            worktree=bool(worktree or worktree_branch or copy_dirty),
            worktree_branch=worktree_branch,
            copy_dirty=copy_dirty,
        )

    return _invoke_slash(_cmd, tokens, FORK_USAGE)


def parse_diff_args(rest: str) -> DiffArgs:
    def _cmd(
        branch_query: str,
        *,
        force: Annotated[bool, Parameter(negative="")] = False,
    ) -> DiffArgs:
        return DiffArgs(branch_query=branch_query, force=force)

    return _invoke_slash(_cmd, _split_slash_tokens(rest), DIFF_USAGE)


def parse_merge_args(rest: str) -> MergeArgs:
    def _cmd(
        *branches: str,
        opts: Annotated[MergeOpts, Parameter(name="*")] = DEFAULT_MERGE_OPTS,
    ) -> MergeArgs:
        if not branches:
            raise ValueError(MERGE_USAGE)
        if len(branches) > 1 and opts.items_spec is not None:
            raise ValueError(f"{MERGE_USAGE} (--items cannot be combined with multiple branches)")
        if len(branches) > 1 and (opts.git_action != "none" or opts.effective_cleanup_worktree):
            raise ValueError(f"{MERGE_USAGE} (--git-apply/--git-merge/--cleanup-worktree require a single branch)")
        mode = opts.resolved_mode
        return MergeArgs(
            branch_query=branches[0],
            branch_queries=tuple(branches),
            replay=(mode == "replay"),
            mode=mode,
            summary=opts.summary,
            items_spec=opts.items_spec,
            force=opts.force,
            dry_run=opts.dry_run,
            git_action=opts.git_action,
            cleanup_worktree=opts.effective_cleanup_worktree,
            force_cleanup=opts.force_cleanup,
            delete_branch=opts.delete_branch,
        )

    return _invoke_slash(_cmd, _split_slash_tokens(rest), MERGE_USAGE)


def parse_tree_args(rest: str) -> TreeOpts:
    def _cmd(*, opts: Annotated[TreeOpts, Parameter(name="*")] = DEFAULT_TREE_OPTS) -> TreeOpts:
        return opts

    return _invoke_slash(_cmd, _split_slash_tokens(rest), TREE_USAGE)
