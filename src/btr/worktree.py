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
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "GitBranchDiff",
    "GitConflictError",
    "GitIntegrateAction",
    "GitIntegrateResult",
    "NotAGitRepoError",
    "WorktreeCleanupResult",
    "WorktreeError",
    "WorktreeInfo",
    "apply_worktree_patch",
    "create_git_worktree",
    "detect_git_repo",
    "generate_git_patch",
    "inspect_git_branch",
    "merge_worktree_branch",
    "remove_git_worktree",
    "slugify_branch_label",
]

type GitIntegrateAction = Literal["none", "apply", "merge"]

_SLUG_RE = re.compile(r"[^a-z0-9]+")


class WorktreeError(RuntimeError):
    """Raised when a git worktree creation, diff, integration, or cleanup operation fails."""


class NotAGitRepoError(WorktreeError):
    """Raised when `--worktree` is requested outside a Git repository."""


class GitConflictError(WorktreeError):
    """Raised when a git apply or git merge conflicts with the target working tree."""

    def __init__(self, message: str, *, conflicts: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.conflicts = tuple(conflicts)


@dataclass(slots=True, frozen=True, kw_only=True)
class WorktreeInfo:
    """Metadata returned when a new isolated git worktree is created for a forked session."""

    repo_root: Path
    worktree_path: Path
    child_workdir: Path
    git_branch: str
    base_commit: str
    base_branch: str
    parent_dirty: bool = False
    copied_dirty: bool = False


@dataclass(slots=True, frozen=True, kw_only=True)
class GitBranchDiff:
    """Read-only git divergence summary for a worktree-backed forked session."""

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
    """Outcome of integrating a worktree branch's code changes into a target repository."""

    action: Literal["apply", "merge"]
    target_repo_root: str
    git_branch: str
    commits_merged: int = 0
    files_changed: tuple[str, ...] = ()
    insertions: int = 0
    deletions: int = 0
    dry_run: bool = False
    summary: str = ""


@dataclass(slots=True, frozen=True, kw_only=True)
class WorktreeCleanupResult:
    """Outcome of removing a session's git worktree (and optionally its git branch)."""

    worktree_path: str
    git_branch: str
    removed_worktree: bool
    deleted_branch: bool
    note: str = ""


def slugify_branch_label(label: str | None, *, max_len: int = 28) -> str:
    """Convert an arbitrary session title into a compact, Git-safe branch slug."""
    raw = (label or "").strip().lower()
    slug = _SLUG_RE.sub("-", raw).strip("-")
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("-")
    return slug or "fork"


def _git_binary() -> str:
    git = shutil.which("git")
    if not git:
        raise WorktreeError("git executable not found on PATH")
    return git


def _run_git(
    args: Sequence[str],
    *,
    cwd: Path,
    input_bytes: bytes | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    run_env = dict(os.environ if env is None else env)
    run_env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(
        [_git_binary(), *args],
        cwd=str(cwd),
        input=input_bytes,
        stdin=subprocess.DEVNULL if input_bytes is None else None,
        capture_output=True,
        env=run_env,
        check=False,
    )
    if check and proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip() or proc.stdout.decode("utf-8", errors="replace").strip()
        raise WorktreeError(f"git {' '.join(args[:3])} failed (exit {proc.returncode}): {err}")
    return proc


@contextlib.contextmanager
def _worktree_lock(home: Path) -> Generator[None]:
    """Serialize `git worktree add/remove` across concurrent coroutines/processes to prevent ref-lock races."""
    wt_dir = home / "worktrees"
    wt_dir.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        yield
        return
    lock_path = wt_dir / ".lock"
    with open(lock_path, "a+b") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def detect_git_repo(workdir: Path) -> tuple[Path, Path, str, str, Path]:
    """Return `(main_repo_root, current_toplevel, head_sha, current_branch, rel_subdir)` for *workdir*."""
    resolved_wd = Path(workdir).expanduser().resolve()
    if not resolved_wd.is_dir():
        raise NotAGitRepoError(f"working directory does not exist: {resolved_wd}")

    top_proc = _run_git(["rev-parse", "--show-toplevel"], cwd=resolved_wd, check=False)
    if top_proc.returncode != 0:
        raise NotAGitRepoError(f"{resolved_wd} is not inside a git repository")
    current_toplevel = Path(top_proc.stdout.decode("utf-8", errors="replace").strip()).resolve()

    head_proc = _run_git(["rev-parse", "--verify", "HEAD"], cwd=current_toplevel, check=False)
    if head_proc.returncode != 0:
        raise WorktreeError(
            f"cannot create git worktree for {current_toplevel}: repository has no commits yet (unborn HEAD)"
        )
    head_sha = head_proc.stdout.decode("utf-8", errors="replace").strip()

    br_proc = _run_git(["symbolic-ref", "--short", "-q", "HEAD"], cwd=current_toplevel, check=False)
    current_branch = br_proc.stdout.decode("utf-8", errors="replace").strip() if br_proc.returncode == 0 else "HEAD"

    # First `worktree <path>` in porcelain listing is always the main repository root (even from nested worktrees).
    main_repo_root = current_toplevel
    list_proc = _run_git(["worktree", "list", "--porcelain"], cwd=current_toplevel, check=False)
    if list_proc.returncode == 0:
        for line in list_proc.stdout.decode("utf-8", errors="replace").splitlines():
            if line.startswith("worktree "):
                candidate = Path(line[len("worktree ") :].strip())
                if candidate.is_dir():
                    main_repo_root = candidate.resolve()
                break

    try:
        rel_subdir = resolved_wd.relative_to(current_toplevel)
    except ValueError:
        rel_subdir = Path(".")
    return main_repo_root, current_toplevel, head_sha, current_branch, rel_subdir


def _snapshot_diff_bytes(
    worktree_dir: Path,
    base_ref: str,
    *,
    extra_args: Sequence[str] = (),
) -> bytes:
    """Compute a diff from *base_ref* to *worktree_dir*'s full working tree (incl. untracked) using a temp index."""
    idx_proc = _run_git(["rev-parse", "--git-path", "index"], cwd=worktree_dir)
    raw_idx = idx_proc.stdout.decode("utf-8", errors="replace").strip()
    idx_path = Path(raw_idx)
    if not idx_path.is_absolute():
        idx_path = (worktree_dir / idx_path).resolve()

    with tempfile.TemporaryDirectory(prefix="btr_git_idx_") as td:
        tmp_idx = Path(td) / "index"
        env = dict(os.environ)
        env["GIT_INDEX_FILE"] = str(tmp_idx)
        env["GIT_TERMINAL_PROMPT"] = "0"
        if idx_path.is_file():
            shutil.copy2(idx_path, tmp_idx)
        else:
            _run_git(["read-tree", "HEAD"], cwd=worktree_dir, env=env)
        _run_git(["add", "-A"], cwd=worktree_dir, env=env)
        proc = _run_git(["diff", "--cached", *extra_args, base_ref], cwd=worktree_dir, env=env)
        return proc.stdout


def _parse_numstat(numstat_text: str) -> tuple[tuple[str, ...], int, int]:
    files: list[str] = []
    insertions = 0
    deletions = 0
    for line in numstat_text.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        add_s, del_s, fname = parts
        if add_s.isdigit():
            insertions += int(add_s)
        if del_s.isdigit():
            deletions += int(del_s)
        if fname:
            files.append(fname)
    return tuple(files), insertions, deletions


def create_git_worktree(
    source_workdir: Path,
    *,
    home: Path,
    label: str | None = None,
    branch_name: str | None = None,
    worktree_path: Path | None = None,
    copy_dirty: bool = False,
) -> WorktreeInfo:
    """Create an isolated `git worktree` and dedicated branch anchored at *source_workdir*'s current `HEAD`."""
    main_repo_root, current_toplevel, head_sha, base_branch, rel_subdir = detect_git_repo(source_workdir)

    status_proc = _run_git(["status", "--porcelain"], cwd=current_toplevel)
    parent_dirty = bool(status_proc.stdout.strip())

    # Snapshot dirty state BEFORE taking the worktree lock (read-only temp index).
    dirty_patch = b""
    if copy_dirty and parent_dirty:
        dirty_patch = _snapshot_diff_bytes(current_toplevel, head_sha, extra_args=("--binary",))

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rand = uuid.uuid4().hex[:6]
    slug = slugify_branch_label(label)

    if branch_name is not None:
        git_branch = branch_name.strip()
        if not git_branch:
            raise WorktreeError("worktree branch name cannot be empty")
        chk = _run_git(["check-ref-format", "--branch", git_branch], cwd=current_toplevel, check=False)
        if chk.returncode != 0:
            raise WorktreeError(f"invalid git branch name {git_branch!r}")
    else:
        git_branch = f"btr/{slug}-{rand}"

    if worktree_path is not None:
        wt_path = Path(worktree_path).expanduser().resolve()
    else:
        wt_path = (home / "worktrees" / f"wt-{ts}-{rand}").resolve()

    if wt_path.exists():
        raise WorktreeError(f"worktree destination already exists: {wt_path}")

    with _worktree_lock(home):
        exists_proc = _run_git(
            ["show-ref", "--verify", "--quiet", f"refs/heads/{git_branch}"],
            cwd=current_toplevel,
            check=False,
        )
        if exists_proc.returncode == 0:
            raise WorktreeError(f"git branch {git_branch!r} already exists")
        wt_path.parent.mkdir(parents=True, exist_ok=True)
        _run_git(
            ["worktree", "add", "-q", "-b", git_branch, str(wt_path), head_sha],
            cwd=current_toplevel,
        )

    copied_dirty = False
    try:
        if dirty_patch:
            _run_git(["apply"], cwd=wt_path, input_bytes=dirty_patch)
            copied_dirty = True
    except BaseException:
        with contextlib.suppress(Exception):
            remove_git_worktree(
                wt_path,
                repo_root=main_repo_root,
                git_branch=git_branch,
                force=True,
                delete_branch=True,
                home=home,
            )
        raise

    candidate_wd = (wt_path / rel_subdir).resolve() if str(rel_subdir) != "." else wt_path
    child_workdir = candidate_wd if candidate_wd.is_dir() else wt_path
    return WorktreeInfo(
        repo_root=main_repo_root,
        worktree_path=wt_path,
        child_workdir=child_workdir,
        git_branch=git_branch,
        base_commit=head_sha,
        base_branch=base_branch,
        parent_dirty=parent_dirty,
        copied_dirty=copied_dirty,
    )


def inspect_git_branch(
    worktree_path: Path | str,
    *,
    base_commit: str = "",
    git_branch: str = "",
    repo_root: Path | str = "",
) -> GitBranchDiff:
    """Inspect commits, dirty files, and diff stats of a worktree-backed branch without mutating git state."""
    wt_str = str(worktree_path or "").strip()
    repo_str = str(repo_root or "").strip()
    br = (git_branch or "").strip()
    base = (base_commit or "").strip()

    wt_path = Path(wt_str).expanduser() if wt_str else None
    wt_exists = bool(wt_path and wt_path.is_dir())
    if wt_exists and wt_path is not None:
        chk = _run_git(["rev-parse", "--is-inside-work-tree"], cwd=wt_path, check=False)
        wt_exists = chk.returncode == 0

    try:
        if wt_exists and wt_path is not None:
            head_sha = _run_git(["rev-parse", "HEAD"], cwd=wt_path).stdout.decode("utf-8", errors="replace").strip()
            if not br:
                b_proc = _run_git(["symbolic-ref", "--short", "-q", "HEAD"], cwd=wt_path, check=False)
                br = b_proc.stdout.decode("utf-8", errors="replace").strip() if b_proc.returncode == 0 else ""
            if not repo_str:
                list_proc = _run_git(["worktree", "list", "--porcelain"], cwd=wt_path, check=False)
                if list_proc.returncode == 0:
                    for line in list_proc.stdout.decode("utf-8", errors="replace").splitlines():
                        if line.startswith("worktree "):
                            repo_str = line[len("worktree ") :].strip()
                            break

            ref_base = base or head_sha
            subjects: list[str] = []
            commits_ahead = 0
            if base:
                cnt_proc = _run_git(["rev-list", "--count", f"{base}..HEAD"], cwd=wt_path, check=False)
                if cnt_proc.returncode == 0:
                    txt = cnt_proc.stdout.decode("utf-8", errors="replace").strip()
                    commits_ahead = int(txt) if txt.isdigit() else 0
                if commits_ahead > 0:
                    log_proc = _run_git(["log", "--oneline", "-n", "12", f"{base}..HEAD"], cwd=wt_path, check=False)
                    if log_proc.returncode == 0:
                        subjects = [
                            ln.strip()
                            for ln in log_proc.stdout.decode("utf-8", errors="replace").splitlines()
                            if ln.strip()
                        ]

            st_proc = _run_git(["status", "--porcelain"], cwd=wt_path)
            dirty_lines = [ln for ln in st_proc.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()]
            dirty_files = len(dirty_lines)

            numstat_raw = _snapshot_diff_bytes(wt_path, ref_base, extra_args=("--numstat",)).decode(
                "utf-8", errors="replace"
            )
            stat_raw = _snapshot_diff_bytes(wt_path, ref_base, extra_args=("--stat",)).decode(
                "utf-8", errors="replace"
            ).strip()
            files_changed, insertions, deletions = _parse_numstat(numstat_raw)
            return GitBranchDiff(
                worktree_path=str(wt_path.resolve()),
                repo_root=repo_str,
                git_branch=br,
                base_commit=ref_base,
                head_commit=head_sha,
                worktree_exists=True,
                commits_ahead=commits_ahead,
                commit_subjects=tuple(subjects),
                dirty_files=dirty_files,
                files_changed=files_changed,
                insertions=insertions,
                deletions=deletions,
                diff_stat=stat_raw,
            )

        # Worktree directory removed on disk: fall back to inspecting committed branch ref in repo_root.
        repo_p = Path(repo_str).expanduser() if repo_str else None
        if repo_p and repo_p.is_dir() and br:
            ref_proc = _run_git(["rev-parse", "--verify", f"refs/heads/{br}"], cwd=repo_p, check=False)
            if ref_proc.returncode == 0:
                head_sha = ref_proc.stdout.decode("utf-8", errors="replace").strip()
                ref_base = base or head_sha
                commits_ahead = 0
                subjects = []
                if base:
                    cnt_proc = _run_git(["rev-list", "--count", f"{base}..refs/heads/{br}"], cwd=repo_p, check=False)
                    if cnt_proc.returncode == 0:
                        txt = cnt_proc.stdout.decode("utf-8", errors="replace").strip()
                        commits_ahead = int(txt) if txt.isdigit() else 0
                    if commits_ahead > 0:
                        log_proc = _run_git(
                            ["log", "--oneline", "-n", "12", f"{base}..refs/heads/{br}"],
                            cwd=repo_p,
                            check=False,
                        )
                        if log_proc.returncode == 0:
                            subjects = [
                                ln.strip()
                                for ln in log_proc.stdout.decode("utf-8", errors="replace").splitlines()
                                if ln.strip()
                            ]
                numstat_raw = _run_git(
                    ["diff", "--numstat", f"{ref_base}..refs/heads/{br}"], cwd=repo_p
                ).stdout.decode("utf-8", errors="replace")
                stat_raw = _run_git(
                    ["diff", "--stat", f"{ref_base}..refs/heads/{br}"], cwd=repo_p
                ).stdout.decode("utf-8", errors="replace").strip()
                files_changed, insertions, deletions = _parse_numstat(numstat_raw)
                return GitBranchDiff(
                    worktree_path=wt_str,
                    repo_root=str(repo_p.resolve()),
                    git_branch=br,
                    base_commit=ref_base,
                    head_commit=head_sha,
                    worktree_exists=False,
                    commits_ahead=commits_ahead,
                    commit_subjects=tuple(subjects),
                    dirty_files=0,
                    files_changed=files_changed,
                    insertions=insertions,
                    deletions=deletions,
                    diff_stat=stat_raw,
                )

        return GitBranchDiff(
            worktree_path=wt_str,
            repo_root=repo_str,
            git_branch=br,
            base_commit=base,
            head_commit="",
            worktree_exists=False,
            commits_ahead=0,
            commit_subjects=(),
            dirty_files=0,
            files_changed=(),
            insertions=0,
            deletions=0,
            diff_stat="",
            error="worktree directory not found on disk and git branch ref unavailable",
        )
    except WorktreeError as exc:
        return GitBranchDiff(
            worktree_path=wt_str,
            repo_root=repo_str,
            git_branch=br,
            base_commit=base,
            head_commit="",
            worktree_exists=wt_exists,
            commits_ahead=0,
            commit_subjects=(),
            dirty_files=0,
            files_changed=(),
            insertions=0,
            deletions=0,
            diff_stat="",
            error=str(exc),
        )


def generate_git_patch(
    worktree_path: Path | str,
    *,
    base_commit: str = "",
    git_branch: str = "",
    repo_root: Path | str = "",
) -> bytes:
    """Return a binary-safe unified diff capturing all committed, dirty, and untracked changes in the branch."""
    wt_str = str(worktree_path or "").strip()
    wt_path = Path(wt_str).expanduser() if wt_str else None
    if wt_path and wt_path.is_dir():
        chk = _run_git(["rev-parse", "--is-inside-work-tree"], cwd=wt_path, check=False)
        if chk.returncode == 0:
            ref_base = (base_commit or "").strip() or _run_git(["rev-parse", "HEAD"], cwd=wt_path).stdout.decode(
                "utf-8", errors="replace"
            ).strip()
            return _snapshot_diff_bytes(wt_path, ref_base, extra_args=("--binary",))

    repo_p = Path(str(repo_root or "").strip()).expanduser() if repo_root else None
    br = (git_branch or "").strip()
    if repo_p and repo_p.is_dir() and br and base_commit:
        return _run_git(["diff", "--binary", f"{base_commit}..refs/heads/{br}"], cwd=repo_p).stdout

    raise WorktreeError("cannot generate git patch: worktree directory is missing and git branch/base ref unavailable")


def apply_worktree_patch(
    target_workdir: Path,
    *,
    worktree_path: Path | str,
    base_commit: str = "",
    git_branch: str = "",
    repo_root: Path | str = "",
    dry_run: bool = False,
) -> GitIntegrateResult:
    """Validate (`git apply --check`) and apply the branch worktree's full diff into *target_workdir*'s repo."""
    _, target_toplevel, _, _, _ = detect_git_repo(target_workdir)
    gdiff = inspect_git_branch(
        worktree_path,
        base_commit=base_commit,
        git_branch=git_branch,
        repo_root=repo_root or target_toplevel,
    )
    if gdiff.error:
        raise WorktreeError(gdiff.error)

    patch = generate_git_patch(
        worktree_path,
        base_commit=gdiff.base_commit,
        git_branch=gdiff.git_branch,
        repo_root=gdiff.repo_root or target_toplevel,
    )
    if not patch:
        raise WorktreeError(f"branch worktree ({gdiff.git_branch or gdiff.worktree_path}) has no git changes to apply")

    chk = _run_git(["apply", "--check"], cwd=target_toplevel, input_bytes=patch, check=False)
    if chk.returncode != 0:
        err = chk.stderr.decode("utf-8", errors="replace").strip()
        raise GitConflictError(
            f"git apply --check failed against {target_toplevel}: {err}",
            conflicts=gdiff.files_changed,
        )

    if not dry_run:
        _run_git(["apply"], cwd=target_toplevel, input_bytes=patch)

    verb = "Would apply" if dry_run else "Applied"
    summary = (
        f"{verb} patch from {gdiff.git_branch or gdiff.worktree_path} "
        f"({len(gdiff.files_changed)} file(s), +{gdiff.insertions}/-{gdiff.deletions})"
    )
    return GitIntegrateResult(
        action="apply",
        target_repo_root=str(target_toplevel),
        git_branch=gdiff.git_branch,
        commits_merged=gdiff.commits_ahead,
        files_changed=gdiff.files_changed,
        insertions=gdiff.insertions,
        deletions=gdiff.deletions,
        dry_run=dry_run,
        summary=summary,
    )


def merge_worktree_branch(
    target_workdir: Path,
    *,
    worktree_path: Path | str,
    base_commit: str = "",
    git_branch: str = "",
    repo_root: Path | str = "",
    dry_run: bool = False,
) -> GitIntegrateResult:
    """Safely `git merge --no-edit <git_branch>` into *target_workdir*'s repo (aborting cleanly on any conflict)."""
    _, target_toplevel, _, _, _ = detect_git_repo(target_workdir)
    br = (git_branch or "").strip()
    if not br:
        raise WorktreeError("branch session has no recorded git_branch to merge")

    ref_chk = _run_git(["show-ref", "--verify", "--quiet", f"refs/heads/{br}"], cwd=target_toplevel, check=False)
    if ref_chk.returncode != 0:
        raise WorktreeError(f"git branch {br!r} does not exist in {target_toplevel}")

    target_status = _run_git(["status", "--porcelain"], cwd=target_toplevel).stdout.decode("utf-8", errors="replace")
    if target_status.strip():
        raise WorktreeError(
            f"target repository {target_toplevel} has uncommitted changes; commit or stash them before --git-merge"
        )

    gdiff = inspect_git_branch(
        worktree_path,
        base_commit=base_commit,
        git_branch=br,
        repo_root=repo_root or target_toplevel,
    )
    if gdiff.worktree_exists and gdiff.dirty_files > 0:
        raise WorktreeError(
            f"branch worktree ({br}) has {gdiff.dirty_files} uncommitted file(s); "
            "commit them first or use --git-apply to apply uncommitted edits as a patch"
        )

    cnt_proc = _run_git(["rev-list", "--count", f"HEAD..refs/heads/{br}"], cwd=target_toplevel)
    cnt_txt = cnt_proc.stdout.decode("utf-8", errors="replace").strip()
    commits_to_merge = int(cnt_txt) if cnt_txt.isdigit() else 0
    if commits_to_merge == 0:
        raise WorktreeError(f"git branch {br!r} has no new commits ahead of target HEAD")

    numstat_raw = _run_git(["diff", "--numstat", f"HEAD...refs/heads/{br}"], cwd=target_toplevel).stdout.decode(
        "utf-8", errors="replace"
    )
    files_changed, insertions, deletions = _parse_numstat(numstat_raw)

    if dry_run:
        mt_proc = _run_git(["merge-tree", "--write-tree", "HEAD", f"refs/heads/{br}"], cwd=target_toplevel, check=False)
        if mt_proc.returncode != 0:
            err = (
                mt_proc.stdout.decode("utf-8", errors="replace").strip()
                or mt_proc.stderr.decode("utf-8", errors="replace").strip()
            )
            # Only treat as conflict if git actually supports `merge-tree --write-tree` (exit 1).
            if mt_proc.returncode == 1:
                conflict_files = [
                    ln.split("\t", 1)[-1].strip()
                    for ln in err.splitlines()
                    if "CONFLICT" in ln or "\t" in ln
                ]
                raise GitConflictError(
                    f"git merge dry-run detected conflicts merging {br!r} into HEAD:\n{err}",
                    conflicts=tuple(dict.fromkeys(conflict_files)),
                )
        summary = (
            f"Would merge git branch {br} ({commits_to_merge} commit(s), "
            f"{len(files_changed)} file(s), +{insertions}/-{deletions})"
        )
        return GitIntegrateResult(
            action="merge",
            target_repo_root=str(target_toplevel),
            git_branch=br,
            commits_merged=commits_to_merge,
            files_changed=files_changed,
            insertions=insertions,
            deletions=deletions,
            dry_run=True,
            summary=summary,
        )

    merge_proc = _run_git(["merge", "--no-edit", br], cwd=target_toplevel, check=False)
    if merge_proc.returncode != 0:
        unmerged_proc = _run_git(
            ["diff", "--name-only", "--diff-filter=U"], cwd=target_toplevel, check=False
        )
        conflicts = tuple(
            ln.strip()
            for ln in unmerged_proc.stdout.decode("utf-8", errors="replace").splitlines()
            if ln.strip()
        )
        _run_git(["merge", "--abort"], cwd=target_toplevel, check=False)
        err = (
            merge_proc.stderr.decode("utf-8", errors="replace").strip()
            or merge_proc.stdout.decode("utf-8", errors="replace").strip()
        )
        detail = f" (conflicting files: {', '.join(conflicts)})" if conflicts else ""
        raise GitConflictError(
            f"git merge {br!r} conflicted and was cleanly aborted{detail}: {err}",
            conflicts=conflicts,
        )

    summary = (
        f"Merged git branch {br} ({commits_to_merge} commit(s), "
        f"{len(files_changed)} file(s), +{insertions}/-{deletions})"
    )
    return GitIntegrateResult(
        action="merge",
        target_repo_root=str(target_toplevel),
        git_branch=br,
        commits_merged=commits_to_merge,
        files_changed=files_changed,
        insertions=insertions,
        deletions=deletions,
        dry_run=False,
        summary=summary,
    )


def remove_git_worktree(
    worktree_path: Path | str,
    *,
    repo_root: Path | str = "",
    git_branch: str = "",
    force: bool = False,
    delete_branch: bool = False,
    home: Path | None = None,
) -> WorktreeCleanupResult:
    """Remove a session's git worktree (and optionally delete its branch safely)."""
    wt_str = str(worktree_path or "").strip()
    if not wt_str:
        raise WorktreeError("no worktree_path recorded for this session")
    wt_path = Path(wt_str).expanduser()
    br = (git_branch or "").strip()

    repo_p: Path | None = Path(str(repo_root).strip()).expanduser() if str(repo_root or "").strip() else None
    if (repo_p is None or not repo_p.is_dir()) and wt_path.is_dir():
        list_proc = _run_git(["worktree", "list", "--porcelain"], cwd=wt_path, check=False)
        if list_proc.returncode == 0:
            for line in list_proc.stdout.decode("utf-8", errors="replace").splitlines():
                if line.startswith("worktree "):
                    candidate = Path(line[len("worktree ") :].strip())
                    if candidate.is_dir():
                        repo_p = candidate.resolve()
                    break

    if repo_p is None or not repo_p.is_dir():
        raise WorktreeError(f"cannot locate git repository root for worktree {wt_str}")

    def _do_remove() -> WorktreeCleanupResult:
        removed_wt = False
        notes: list[str] = []
        if wt_path.exists():
            cmd = ["worktree", "remove"]
            if force:
                cmd.append("--force")
            cmd.append(str(wt_path))
            _run_git(cmd, cwd=repo_p)
            removed_wt = True
        else:
            _run_git(["worktree", "prune"], cwd=repo_p, check=False)
            notes.append("worktree directory was already absent (pruned git metadata)")

        deleted_br = False
        if delete_branch and br:
            ref_chk = _run_git(["show-ref", "--verify", "--quiet", f"refs/heads/{br}"], cwd=repo_p, check=False)
            if ref_chk.returncode == 0:
                flag = "-D" if force else "-d"
                del_proc = _run_git(["branch", flag, br], cwd=repo_p, check=False)
                if del_proc.returncode == 0:
                    deleted_br = True
                else:
                    err = del_proc.stderr.decode("utf-8", errors="replace").strip()
                    raise WorktreeError(f"worktree removed, but failed to delete branch {br!r}: {err}")
            else:
                notes.append(f"branch {br!r} already absent")

        return WorktreeCleanupResult(
            worktree_path=str(wt_path),
            git_branch=br,
            removed_worktree=removed_wt,
            deleted_branch=deleted_br,
            note="; ".join(notes),
        )

    if home is not None:
        with _worktree_lock(home):
            return _do_remove()
    return _do_remove()
