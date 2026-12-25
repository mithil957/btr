"""Git worktree coupling for isolated code + context forking, unified diffing, integration, and cleanup."""
from __future__ import annotations

import contextlib
import datetime as _dt
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "GitBranchDiff", "GitConflictError", "GitIntegrateAction", "GitIntegrateResult", "NotAGitRepoError",
    "WorktreeCleanupResult", "WorktreeError", "WorktreeInfo", "apply_worktree_patch", "create_git_worktree",
    "detect_git_repo", "generate_git_patch", "inspect_git_branch", "merge_worktree_branch", "remove_git_worktree",
    "slugify_branch_label",
]

type GitIntegrateAction = Literal["none", "apply", "merge"]
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class WorktreeError(RuntimeError):
    """Raised when a git worktree creation, diff, integration, or cleanup operation fails."""


class NotAGitRepoError(WorktreeError):
    """Raised when `--worktree` is requested outside a Git repository."""


class GitConflictError(WorktreeError):
    def __init__(self, message: str, *, conflicts: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.conflicts = tuple(conflicts)


@dataclass(slots=True, frozen=True, kw_only=True)
class WorktreeInfo:
    repo_root: Path
    worktree_path: Path
    child_workdir: Path
    git_branch: str
    base_commit: str
    base_branch: str
    base_tree: str = ""
    parent_dirty: bool = False
    copied_dirty: bool = False


@dataclass(slots=True, frozen=True, kw_only=True)
class GitBranchDiff:
    worktree_path: str
    repo_root: str
    git_branch: str
    base_commit: str
    head_commit: str
    worktree_exists: bool
    commits_ahead: int
    commit_subjects: tuple[str, ...]
    dirty_files: int
    files_changed: tuple[str, ...]
    insertions: int
    deletions: int
    diff_stat: str
    error: str = ""

    @property
    def has_changes(self) -> bool:
        return bool(self.commits_ahead or self.dirty_files or self.files_changed)


@dataclass(slots=True, frozen=True, kw_only=True)
class GitIntegrateResult:
    action: Literal["apply", "merge"]
    target_repo_root: str
    git_branch: str
    commits_merged: int = 0
    files_changed: tuple[str, ...] = ()
    insertions: int = 0
    deletions: int = 0
    dry_run: bool = False
    summary: str = ""
    applied_tree: str = ""


@dataclass(slots=True, frozen=True, kw_only=True)
class WorktreeCleanupResult:
    worktree_path: str
    git_branch: str
    removed_worktree: bool
    deleted_branch: bool
    note: str = ""


def slugify_branch_label(label: str | None, *, max_len: int = 28) -> str:
    slug = _SLUG_RE.sub("-", (label or "").strip().lower()).strip("-")
    return (slug[:max_len].rstrip("-") if len(slug) > max_len else slug) or "fork"


def _run_git(args: Sequence[str], *, cwd: Path, input_bytes: bytes | None = None, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    if not (git := shutil.which("git")):
        raise WorktreeError("git executable not found on PATH")
    run_env = {**(os.environ if env is None else env), "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.run([git, *args], cwd=str(cwd), input=input_bytes, stdin=subprocess.DEVNULL if input_bytes is None else None, capture_output=True, env=run_env, check=False)
    if check and proc.returncode != 0:
        err = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()
        raise WorktreeError(f"git {' '.join(args[:3])} failed (exit {proc.returncode}): {err}")
    return proc


def _git_str(args: Sequence[str], *, cwd: Path, check: bool = True, env: dict[str, str] | None = None) -> str:
    p = _run_git(args, cwd=cwd, check=check, env=env)
    return p.stdout.decode("utf-8", errors="replace").strip() if p.returncode == 0 else ""


@contextlib.contextmanager
def _worktree_lock(home: Path) -> Generator[None]:
    wt_dir = home / "worktrees"
    wt_dir.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        yield
        return
    with open(wt_dir / ".lock", "a+b") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _main_repo_from_worktree(cwd: Path) -> Path | None:
    for line in _git_str(["worktree", "list", "--porcelain"], cwd=cwd, check=False).splitlines():
        if line.startswith("worktree "):
            if (cand := Path(line[9:].strip())).is_dir():
                return cand.resolve()
            break
    return None


def detect_git_repo(workdir: Path) -> tuple[Path, Path, str, str, Path]:
    resolved = Path(workdir).expanduser().resolve()
    if not resolved.is_dir():
        raise NotAGitRepoError(f"working directory does not exist: {resolved}")
    if not (top_s := _git_str(["rev-parse", "--show-toplevel"], cwd=resolved, check=False)):
        raise NotAGitRepoError(f"{resolved} is not inside a git repository")
    toplevel = Path(top_s).resolve()
    if not (head_sha := _git_str(["rev-parse", "--verify", "HEAD"], cwd=toplevel, check=False)):
        raise WorktreeError(f"cannot create git worktree for {toplevel}: repository has no commits yet (unborn HEAD)")
    branch = _git_str(["symbolic-ref", "--short", "-q", "HEAD"], cwd=toplevel, check=False) or "HEAD"
    main_root = _main_repo_from_worktree(toplevel) or toplevel
    try:
        rel = resolved.relative_to(toplevel)
    except ValueError:
        rel = Path(".")
    return main_root, toplevel, head_sha, branch, rel


@contextlib.contextmanager
def _staged_temp_index(worktree_dir: Path) -> Generator[dict[str, str]]:
    """Build a temporary Git index containing *worktree_dir*'s full working tree (including untracked files)."""
    raw_idx = _git_str(["rev-parse", "--git-path", "index"], cwd=worktree_dir)
    idx_path = Path(raw_idx) if Path(raw_idx).is_absolute() else (worktree_dir / raw_idx).resolve()
    with tempfile.TemporaryDirectory(prefix="btr_git_idx_") as td:
        tmp_idx = Path(td) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(tmp_idx), "GIT_TERMINAL_PROMPT": "0"}
        if idx_path.is_file():
            shutil.copy2(idx_path, tmp_idx)
        else:
            _run_git(["read-tree", "HEAD"], cwd=worktree_dir, env=env)
        _run_git(["add", "-A"], cwd=worktree_dir, env=env)
        yield env


def _snapshot_tree_sha(worktree_dir: Path) -> str:
    with _staged_temp_index(worktree_dir) as env:
        return _git_str(["write-tree"], cwd=worktree_dir, env=env)


def _snapshot_diff_bytes(worktree_dir: Path, base_ref: str, *, extra_args: Sequence[str] = ()) -> bytes:
    with _staged_temp_index(worktree_dir) as env:
        return _run_git(["diff", "--cached", *extra_args, base_ref], cwd=worktree_dir, env=env).stdout


def _tree_exists(repo_dir: Path, tree_sha: str) -> bool:
    return bool((sha := tree_sha.strip()) and _run_git(["cat-file", "-e", f"{sha}^{{tree}}"], cwd=repo_dir, check=False).returncode == 0)


def _resolve_diff_base(repo_dir: Path, *, head_ref: str, base_commit: str = "", base_tree: str = "", last_applied_tree: str = "", target_head: str = "") -> str:
    for candidate in (last_applied_tree, base_tree):
        if candidate.strip() and _tree_exists(repo_dir, candidate):
            return candidate.strip()
    t_head, b_commit = target_head.strip(), base_commit.strip()
    if t_head and head_ref and (mb := _git_str(["merge-base", t_head, head_ref], cwd=repo_dir, check=False)) and (not b_commit or _run_git(["merge-base", "--is-ancestor", b_commit, mb], cwd=repo_dir, check=False).returncode == 0):
        return mb
    return b_commit or head_ref


def _parse_numstat(text: str) -> tuple[tuple[str, ...], int, int]:
    files, ins, dels = [], 0, 0
    for line in text.splitlines():
        if len(parts := line.split("\t", 2)) == 3:
            if parts[0].isdigit():
                ins += int(parts[0])
            if parts[1].isdigit():
                dels += int(parts[1])
            if parts[2]:
                files.append(parts[2])
    return tuple(files), ins, dels


def _commits_ahead(cwd: Path, base: str, head_ref: str) -> tuple[int, tuple[str, ...]]:
    if not base:
        return 0, ()
    cnt_txt = _git_str(["rev-list", "--count", f"{base}..{head_ref}"], cwd=cwd, check=False)
    count = int(cnt_txt) if cnt_txt.isdigit() else 0
    if count <= 0:
        return 0, ()
    subjects = tuple(ln.strip() for ln in _git_str(["log", "--oneline", "-n", "12", f"{base}..{head_ref}"], cwd=cwd, check=False).splitlines() if ln.strip())
    return count, subjects


def create_git_worktree(
    source_workdir: Path, *, home: Path, label: str | None = None,
    branch_name: str | None = None, worktree_path: Path | None = None, copy_dirty: bool = False,
) -> WorktreeInfo:
    main_root, toplevel, head_sha, base_branch, rel_subdir = detect_git_repo(source_workdir)
    parent_dirty = bool(_run_git(["status", "--porcelain"], cwd=toplevel).stdout.strip())
    dirty_patch = _snapshot_diff_bytes(toplevel, head_sha, extra_args=("--binary",)) if (copy_dirty and parent_dirty) else b""

    ts, rand = _dt.datetime.now().strftime("%Y%m%d-%H%M%S"), uuid.uuid4().hex[:6]
    if branch_name is not None:
        git_branch = branch_name.strip()
        if not git_branch:
            raise WorktreeError("worktree branch name cannot be empty")
        if _run_git(["check-ref-format", "--branch", git_branch], cwd=toplevel, check=False).returncode != 0:
            raise WorktreeError(f"invalid git branch name {git_branch!r}")
    else:
        git_branch = f"btr/{slugify_branch_label(label)}-{rand}"

    wt_path = (Path(worktree_path).expanduser() if worktree_path is not None else (home / "worktrees" / f"wt-{ts}-{rand}")).resolve()
    if wt_path.exists():
        raise WorktreeError(f"worktree destination already exists: {wt_path}")

    with _worktree_lock(home):
        if _run_git(["show-ref", "--verify", "--quiet", f"refs/heads/{git_branch}"], cwd=toplevel, check=False).returncode == 0:
            raise WorktreeError(f"git branch {git_branch!r} already exists")
        wt_path.parent.mkdir(parents=True, exist_ok=True)
        _run_git(["worktree", "add", "-q", "-b", git_branch, str(wt_path), head_sha], cwd=toplevel)

    copied_dirty, base_tree = False, ""
    try:
        if dirty_patch:
            _run_git(["apply"], cwd=wt_path, input_bytes=dirty_patch)
            copied_dirty, base_tree = True, _snapshot_tree_sha(wt_path)
    except BaseException:
        with contextlib.suppress(Exception):
            remove_git_worktree(wt_path, repo_root=main_root, git_branch=git_branch, force=True, delete_branch=True, home=home)
        raise

    cand_wd = (wt_path / rel_subdir).resolve() if str(rel_subdir) != "." else wt_path
    return WorktreeInfo(repo_root=main_root, worktree_path=wt_path, child_workdir=cand_wd if cand_wd.is_dir() else wt_path, git_branch=git_branch, base_commit=head_sha, base_branch=base_branch, base_tree=base_tree, parent_dirty=parent_dirty, copied_dirty=copied_dirty)


def inspect_git_branch(
    worktree_path: Path | str, *, base_commit: str = "", base_tree: str = "",
    last_applied_tree: str = "", target_head: str = "", git_branch: str = "", repo_root: Path | str = "",
) -> GitBranchDiff:
    wt_str, repo_str, br, base = str(worktree_path or "").strip(), str(repo_root or "").strip(), (git_branch or "").strip(), (base_commit or "").strip()
    wt_path = Path(wt_str).expanduser() if wt_str else None
    wt_exists = bool(wt_path and wt_path.is_dir() and _run_git(["rev-parse", "--is-inside-work-tree"], cwd=wt_path, check=False).returncode == 0)

    def _err_diff(msg: str) -> GitBranchDiff:
        return GitBranchDiff(worktree_path=wt_str, repo_root=repo_str, git_branch=br, base_commit=base, head_commit="", worktree_exists=wt_exists, commits_ahead=0, commit_subjects=(), dirty_files=0, files_changed=(), insertions=0, deletions=0, diff_stat="", error=msg)

    try:
        if wt_exists and wt_path is not None:
            head_sha = _git_str(["rev-parse", "HEAD"], cwd=wt_path)
            br = br or _git_str(["symbolic-ref", "--short", "-q", "HEAD"], cwd=wt_path, check=False)
            if not repo_str and (mr := _main_repo_from_worktree(wt_path)):
                repo_str = str(mr)
            ref_base = _resolve_diff_base(wt_path, head_ref=head_sha, base_commit=base, base_tree=base_tree, last_applied_tree=last_applied_tree, target_head=target_head)
            ahead, subjects = _commits_ahead(wt_path, base, "HEAD")
            dirty = sum(bool(ln.strip()) for ln in _run_git(["status", "--porcelain"], cwd=wt_path).stdout.decode("utf-8", errors="replace").splitlines())
            files, ins, dels = _parse_numstat(_snapshot_diff_bytes(wt_path, ref_base, extra_args=("--numstat",)).decode("utf-8", errors="replace"))
            stat_raw = _snapshot_diff_bytes(wt_path, ref_base, extra_args=("--stat",)).decode("utf-8", errors="replace").strip()
            return GitBranchDiff(worktree_path=str(wt_path.resolve()), repo_root=repo_str, git_branch=br, base_commit=base or head_sha, head_commit=head_sha, worktree_exists=True, commits_ahead=ahead, commit_subjects=subjects, dirty_files=dirty, files_changed=files, insertions=ins, deletions=dels, diff_stat=stat_raw)

        repo_p = Path(repo_str).expanduser() if repo_str else None
        if repo_p and repo_p.is_dir() and br and (head_sha := _git_str(["rev-parse", "--verify", f"refs/heads/{br}"], cwd=repo_p, check=False)):
            ref_base = _resolve_diff_base(repo_p, head_ref=f"refs/heads/{br}", base_commit=base, base_tree=base_tree, last_applied_tree=last_applied_tree, target_head=target_head)
            ahead, subjects = _commits_ahead(repo_p, base, f"refs/heads/{br}")
            files, ins, dels = _parse_numstat(_run_git(["diff", "--numstat", ref_base, f"refs/heads/{br}"], cwd=repo_p).stdout.decode("utf-8", errors="replace"))
            stat_raw = _run_git(["diff", "--stat", ref_base, f"refs/heads/{br}"], cwd=repo_p).stdout.decode("utf-8", errors="replace").strip()
            return GitBranchDiff(worktree_path=wt_str, repo_root=str(repo_p.resolve()), git_branch=br, base_commit=base or head_sha, head_commit=head_sha, worktree_exists=False, commits_ahead=ahead, commit_subjects=subjects, dirty_files=0, files_changed=files, insertions=ins, deletions=dels, diff_stat=stat_raw)

        return _err_diff("worktree directory not found on disk and git branch ref unavailable")
    except WorktreeError as exc:
        return _err_diff(str(exc))


def generate_git_patch(
    worktree_path: Path | str, *, base_commit: str = "", base_tree: str = "",
    last_applied_tree: str = "", target_head: str = "", git_branch: str = "", repo_root: Path | str = "",
) -> bytes:
    wt_path = Path(s).expanduser() if (s := str(worktree_path or "").strip()) else None
    if wt_path and wt_path.is_dir() and _run_git(["rev-parse", "--is-inside-work-tree"], cwd=wt_path, check=False).returncode == 0:
        ref_base = _resolve_diff_base(wt_path, head_ref=_git_str(["rev-parse", "HEAD"], cwd=wt_path), base_commit=base_commit, base_tree=base_tree, last_applied_tree=last_applied_tree, target_head=target_head)
        return _snapshot_diff_bytes(wt_path, ref_base, extra_args=("--binary",))
    repo_p = Path(str(repo_root or "").strip()).expanduser() if repo_root else None
    br = (git_branch or "").strip()
    if repo_p and repo_p.is_dir() and br and (base_commit or base_tree or last_applied_tree):
        ref_base = _resolve_diff_base(repo_p, head_ref=f"refs/heads/{br}", base_commit=base_commit, base_tree=base_tree, last_applied_tree=last_applied_tree, target_head=target_head)
        return _run_git(["diff", "--binary", ref_base, f"refs/heads/{br}"], cwd=repo_p).stdout
    raise WorktreeError("cannot generate git patch: worktree directory is missing and git branch/base ref unavailable")


def apply_worktree_patch(
    target_workdir: Path, *, worktree_path: Path | str, base_commit: str = "", base_tree: str = "",
    last_applied_tree: str = "", git_branch: str = "", repo_root: Path | str = "", dry_run: bool = False,
) -> GitIntegrateResult:
    _, target_top, target_head, _, _ = detect_git_repo(target_workdir)
    gdiff = inspect_git_branch(worktree_path, base_commit=base_commit, base_tree=base_tree, last_applied_tree=last_applied_tree, target_head=target_head, git_branch=git_branch, repo_root=repo_root or target_top)
    if gdiff.error:
        raise WorktreeError(gdiff.error)
    patch = generate_git_patch(worktree_path, base_commit=gdiff.base_commit, base_tree=base_tree, last_applied_tree=last_applied_tree, target_head=target_head, git_branch=gdiff.git_branch, repo_root=gdiff.repo_root or target_top)
    if not patch:
        raise WorktreeError(f"branch worktree ({gdiff.git_branch or gdiff.worktree_path}) has no git changes to apply")
    chk = _run_git(["apply", "--check"], cwd=target_top, input_bytes=patch, check=False)
    if chk.returncode != 0:
        raise GitConflictError(f"git apply --check failed against {target_top}: {chk.stderr.decode('utf-8', errors='replace').strip()}", conflicts=gdiff.files_changed)
    applied_tree = ""
    if not dry_run:
        _run_git(["apply"], cwd=target_top, input_bytes=patch)
        wt_p = Path(gdiff.worktree_path) if gdiff.worktree_path else None
        if gdiff.worktree_exists and wt_p is not None and wt_p.is_dir():
            with contextlib.suppress(WorktreeError):
                applied_tree = _snapshot_tree_sha(wt_p)
        elif gdiff.git_branch:
            applied_tree = _git_str(["rev-parse", f"refs/heads/{gdiff.git_branch}^{{tree}}"], cwd=target_top, check=False)
    summary = f"{'Would apply' if dry_run else 'Applied'} patch from {gdiff.git_branch or gdiff.worktree_path} ({len(gdiff.files_changed)} file(s), +{gdiff.insertions}/-{gdiff.deletions})"
    return GitIntegrateResult(action="apply", target_repo_root=str(target_top), git_branch=gdiff.git_branch, commits_merged=gdiff.commits_ahead, files_changed=gdiff.files_changed, insertions=gdiff.insertions, deletions=gdiff.deletions, dry_run=dry_run, summary=summary, applied_tree=applied_tree)


def merge_worktree_branch(
    target_workdir: Path, *, worktree_path: Path | str, base_commit: str = "",
    git_branch: str = "", repo_root: Path | str = "", dry_run: bool = False,
) -> GitIntegrateResult:
    _, target_top, _, _, _ = detect_git_repo(target_workdir)
    if not (br := (git_branch or "").strip()):
        raise WorktreeError("branch session has no recorded git_branch to merge")
    if _run_git(["show-ref", "--verify", "--quiet", f"refs/heads/{br}"], cwd=target_top, check=False).returncode != 0:
        raise WorktreeError(f"git branch {br!r} does not exist in {target_top}")
    if _run_git(["status", "--porcelain"], cwd=target_top).stdout.strip():
        raise WorktreeError(f"target repository {target_top} has uncommitted changes; commit or stash them before --git-merge")
    gdiff = inspect_git_branch(worktree_path, base_commit=base_commit, git_branch=br, repo_root=repo_root or target_top)
    if gdiff.worktree_exists and gdiff.dirty_files > 0:
        raise WorktreeError(f"branch worktree ({br}) has {gdiff.dirty_files} uncommitted file(s); commit them first or use --git-apply to apply uncommitted edits as a patch")
    cnt_txt = _git_str(["rev-list", "--count", f"HEAD..refs/heads/{br}"], cwd=target_top)
    commits = int(cnt_txt) if cnt_txt.isdigit() else 0
    if commits == 0:
        raise WorktreeError(f"git branch {br!r} has no new commits ahead of target HEAD")
    files, ins, dels = _parse_numstat(_run_git(["diff", "--numstat", f"HEAD...refs/heads/{br}"], cwd=target_top).stdout.decode("utf-8", errors="replace"))

    if dry_run:
        mt = _run_git(["merge-tree", "--write-tree", "HEAD", f"refs/heads/{br}"], cwd=target_top, check=False)
        if mt.returncode == 1:
            err = (mt.stdout or mt.stderr).decode("utf-8", errors="replace").strip()
            conflicts = tuple(dict.fromkeys(ln.split("\t", 1)[-1].strip() for ln in err.splitlines() if "CONFLICT" in ln or "\t" in ln))
            raise GitConflictError(f"git merge dry-run detected conflicts merging {br!r} into HEAD:\n{err}", conflicts=conflicts)
        return GitIntegrateResult(action="merge", target_repo_root=str(target_top), git_branch=br, commits_merged=commits, files_changed=files, insertions=ins, deletions=dels, dry_run=True, summary=f"Would merge git branch {br} ({commits} commit(s), {len(files)} file(s), +{ins}/-{dels})")

    mp = _run_git(["merge", "--no-edit", br], cwd=target_top, check=False)
    if mp.returncode != 0:
        conflicts = tuple(ln.strip() for ln in _git_str(["diff", "--name-only", "--diff-filter=U"], cwd=target_top, check=False).splitlines() if ln.strip())
        _run_git(["merge", "--abort"], cwd=target_top, check=False)
        err = (mp.stderr or mp.stdout).decode("utf-8", errors="replace").strip()
        raise GitConflictError(f"git merge {br!r} conflicted and was cleanly aborted{f' (conflicting files: {', '.join(conflicts)})' if conflicts else ''}: {err}", conflicts=conflicts)
    return GitIntegrateResult(action="merge", target_repo_root=str(target_top), git_branch=br, commits_merged=commits, files_changed=files, insertions=ins, deletions=dels, dry_run=False, summary=f"Merged git branch {br} ({commits} commit(s), {len(files)} file(s), +{ins}/-{dels})")


def remove_git_worktree(
    worktree_path: Path | str, *, repo_root: Path | str = "", git_branch: str = "",
    force: bool = False, delete_branch: bool = False, home: Path | None = None,
) -> WorktreeCleanupResult:
    if not (wt_str := str(worktree_path or "").strip()):
        raise WorktreeError("no worktree_path recorded for this session")
    wt_path, br = Path(wt_str).expanduser(), (git_branch or "").strip()
    repo_p: Path | None = Path(s).expanduser() if (s := str(repo_root or "").strip()) else None
    if (repo_p is None or not repo_p.is_dir()) and wt_path.is_dir():
        repo_p = _main_repo_from_worktree(wt_path)
    if repo_p is None or not repo_p.is_dir():
        raise WorktreeError(f"cannot locate git repository root for worktree {wt_str}")

    def _do() -> WorktreeCleanupResult:
        removed, notes = False, []
        if wt_path.exists():
            _run_git(["worktree", "remove", *(["--force"] if force else []), str(wt_path)], cwd=repo_p)
            removed = True
        else:
            _run_git(["worktree", "prune"], cwd=repo_p, check=False)
            notes.append("worktree directory was already absent (pruned git metadata)")
        deleted = False
        if delete_branch and br:
            if _run_git(["show-ref", "--verify", "--quiet", f"refs/heads/{br}"], cwd=repo_p, check=False).returncode == 0:
                dp = _run_git(["branch", "-D" if force else "-d", br], cwd=repo_p, check=False)
                if dp.returncode != 0:
                    raise WorktreeError(f"worktree removed, but failed to delete branch {br!r}: {dp.stderr.decode('utf-8', errors='replace').strip()}")
                deleted = True
            else:
                notes.append(f"branch {br!r} already absent")
        return WorktreeCleanupResult(worktree_path=str(wt_path), git_branch=br, removed_worktree=removed, deleted_branch=deleted, note="; ".join(notes))

    if home is not None:
        with _worktree_lock(home):
            return _do()
    return _do()
