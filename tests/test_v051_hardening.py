"""Regression tests for v0.5.1 audit hardening (Tickets 20, 21, 22)."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

from btr import branch_cli, cli, session_ops
from btr.commands import dispatch_slash_command
from btr.config import Config, ensure_home
from btr.ctx import parse_index_spec, plan_prune
from btr.dream_shell import DreamShellExecutor, build_bwrap_args, build_seatbelt_profile
from btr.engine import TurnEngine, format_session_header, project_provider_items
from btr.events import RunFinishedEvent
from btr.fanout import ForkRunSpec, fanout_forks, integrate_branch_git_only, run_fork_headless
from btr.memory import MemoryReader, MemoryStore
from btr.models import resolve_model_spec
from btr.providers.base import ProviderRequestError, ProviderTransientError
from btr.providers.gemini import GeminiHttpProvider
from btr.providers.openai_compat import OpenAICompatibleHttpProvider, build_openai_request_body
from btr.providers.replay import ReplayProvider
from btr.readonly_shell import ReadOnlySandboxUnavailableError, ReadOnlyShellExecutor, resolve_readonly_sandbox_backend
from btr.runtime import SessionRuntime
from btr.session import SessionStore
from btr.shell import PosixBashExecutor
from btr.transcript import validate_tool_call_protocol
from btr.types import (
    AssistantItem,
    CustomItem,
    HarnessNote,
    ToolCall,
    ToolResultItem,
    TurnResult,
    Usage,
)
from btr.worktree import WorktreeError
from btr_extras.acp import _AVAILABLE_COMMANDS, AcpServer


class TestTicket20ForkMergeTranscriptHardening(unittest.TestCase):
    """Ticket 20: ForkBoundary prefix digest, mid-turn flush, CustomItem monotonic anchors, replay protocol, REPL /merge."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home = ensure_home(self.root / "home")
        self.workdir = self.root / "repo"
        self.workdir.mkdir()
        self.store = SessionStore(self.home)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ctx_prune_on_forked_session_disables_stale_cache_pin_and_preserves_openai_protocol(self) -> None:
        shell = PosixBashExecutor()
        with self.store.create(Config(workdir=str(self.workdir)), title="parent", shell=shell.shell_name) as parent:
            parent.transcript.append_user("Turn 1")
            parent.transcript.append_assistant(
                "Calling tool",
                [ToolCall(id="c1", name="shell", command="echo 1", description="echo 1")],
            )
            parent.transcript.append_tool_result("c1", command="echo 1", exit_code=0, output="1\n")
            parent.transcript.append_harness_note("[btr] turn 1 | context 100 tokens")
            parent.transcript.append_assistant("Done turn 1")
            parent.transcript.append_harness_note("[btr] turn 2 | context 200 tokens")
            parent.transcript.save(mark_good=True)
            parent_id = parent.session_id

        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(
            self.store, p_ro, title="child", preserve_cache=True
        ) as child:
            # Prune items 1:3 (keeping item 0 intact, shrinking transcript by 2 items).
            indices = parse_index_spec("1:3", len(child.transcript.items))
            plan = plan_prune(child.transcript.items, indices, summary="pruned turn 1")
            child.transcript.replace_items(plan.new_items)

            # New post-fork tool turn lands right over the old fork_item_index=6.
            child.transcript.append_user("Turn 2 in child")
            child.transcript.append_assistant(
                "Running test",
                [ToolCall(id="c2", name="shell", command="echo 2", description="echo 2")],
            )
            child.transcript.append_tool_result("c2", command="echo 2", exit_code=0, output="2\n")
            child.transcript.save(mark_good=True)

            header = format_session_header(child, shell)
            projected = project_provider_items(child, shell, child.transcript.items)
            # Pre-fork prefix digest changed -> cache-pinning cleanly disabled, child header emitted!
            self.assertIn(f"session_id: {child.session_id}", header)
            self.assertEqual(len(projected), len(child.transcript.items))
            validate_tool_call_protocol(projected)

            spec = resolve_model_spec("openai", "gpt-5.2", home=self.home)
            body = build_openai_request_body(projected, spec=spec, session_header=header, shell_name=shell.shell_name)
            msgs = body["messages"]
            for i, msg in enumerate(msgs):
                if msg["role"] == "assistant" and msg.get("tool_calls"):
                    self.assertLess(i + 1, len(msgs))
                    self.assertEqual(msgs[i + 1]["role"], "tool")

    @unittest.skipIf(os.name == "nt", "POSIX shell self-fork test")
    def test_mid_turn_live_self_fork_inherits_inflight_assistant_and_earlier_tool_results(self) -> None:
        src_root = str(Path(__file__).resolve().parents[1] / "src")
        fork_cmd = f'PYTHONPATH="{src_root}" "{sys.executable}" -m btr fork "$BTR_SESSION_ID" --json --home "{self.home}"'
        prov = ReplayProvider(
            [
                TurnResult(
                    text="Plan: read secret then fork so child inherits finding.",
                    tool_calls=[
                        ToolCall(id="tc1", name="shell", command='echo "SECRET_FINDING_42"', description="read secret"),
                        ToolCall(id="tc2", name="shell", command=fork_cmd, description="self fork"),
                    ],
                    usage=Usage(input_tokens=100, output_tokens=50),
                ),
                TurnResult(text="All done.", tool_calls=[], usage=Usage(input_tokens=200, output_tokens=20)),
            ]
        )

        async def _run() -> None:
            with self.store.create(Config(workdir=str(self.workdir)), title="live-parent") as sess:
                eng = TurnEngine(session=sess, provider=prov, shell=PosixBashExecutor())
                async for _ in eng.run_turn("Read secret then fork"):
                    pass
                tc2_out = next(
                    it.output for it in sess.transcript.items if isinstance(it, ToolResultItem) and it.call_id == "tc2"
                )
                fork_meta = json.loads(tc2_out.rsplit("[exit ", 1)[0].strip())
                child_id = fork_meta["session_id"]

                with self.store.open_readonly(child_id) as child:
                    # Child must inherit: [UserItem, AssistantItem(tc1, tc2), ToolResultItem(tc1), repaired ToolResultItem(tc2)]
                    self.assertTrue(any(isinstance(it, AssistantItem) and "Plan:" in it.content for it in child.transcript.items))
                    self.assertTrue(
                        any(isinstance(it, ToolResultItem) and "SECRET_FINDING_42" in it.output for it in child.transcript.items)
                    )
                    # Open tc2 repaired cleanly so child transcript is protocol-valid.
                    validate_tool_call_protocol(child.transcript.items)

        asyncio.run(_run())

    def test_duplicate_custom_item_post_fork_does_not_drop_turns(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="parent") as parent:
            parent.transcript.append_user("Initial prompt")
            parent.transcript.items.append(CustomItem(role="summary", data={"role": "summary", "content": "checkpoint"}))
            parent.transcript.save(mark_good=True)
            parent_id = parent.session_id

        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(
            self.store, p_ro, title="child"
        ) as child:
            br_id = child.session_id
            child.transcript.append_user("Discovery 1")
            child.transcript.append_assistant("Found bug in auth.py")
            child.transcript.append_user("Discovery 2")
            child.transcript.append_assistant("Fix verified")
            child.transcript.items.append(CustomItem(role="summary", data={"role": "summary", "content": "checkpoint"}))
            child.transcript.save(mark_good=True)

        with self.store.open_readonly(parent_id) as p_ro, self.store.open_readonly(br_id) as b_ro:
            diff = session_ops.diff_branch(p_ro, b_ro)
            self.assertEqual(diff.fork_item_index, 2)
            self.assertEqual(diff.pending_items, 5)

    def test_replay_validation_rejects_empty_call_id_and_interleaved_user_and_cherry_pick_uses_fifo(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="parent") as parent:
            parent.transcript.append_user("Start")
            parent.transcript.save(mark_good=True)
            parent_id = parent.session_id

        # 1. Empty tool_call id must be rejected.
        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(self.store, p_ro, title="empty-cid") as br_a:
            br_a_id = br_a.session_id
            br_a.transcript.append_user("Run")
            br_a.transcript.append_assistant("calling", [ToolCall(id="", name="shell", command="echo x", description="x")])
            br_a.transcript.save(mark_good=True)

        # 2. Interleaved UserItem between Assistant(tool_calls) and ToolResult must be rejected.
        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(self.store, p_ro, title="interleaved") as br_b:
            br_b_id = br_b.session_id
            br_b.transcript.append_user("Run B")
            br_b.transcript.append_assistant("calling", [ToolCall(id="c_inter", name="shell", command="echo y", description="y")])
            br_b.transcript.append_user("Interleaved user prompt")
            br_b.transcript.append_tool_result("c_inter", command="echo y", exit_code=0, output="y")
            br_b.transcript.save(mark_good=True)

        # 3. Cherry-pick duplicate call_id across two turns must pull the matching second AssistantItem via FIFO.
        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(self.store, p_ro, title="dup-cid") as br_c:
            br_c_id = br_c.session_id
            br_c.transcript.append_assistant("Step 1", [ToolCall(id="call_0", name="shell", command="echo 1", description="1")])
            br_c.transcript.append_tool_result("call_0", command="echo 1", exit_code=0, output="1")
            br_c.transcript.append_assistant("Step 2", [ToolCall(id="call_0", name="shell", command="echo 2", description="2")])
            br_c.transcript.append_tool_result("call_0", command="echo 2", exit_code=0, output="2")
            br_c.transcript.save(mark_good=True)

        with self.store.open(parent_id) as target:
            with self.store.open_readonly(br_a_id) as b_a, self.assertRaisesRegex(ValueError, "empty tool_call id"):
                session_ops.merge(target, b_a, mode="replay")
            with self.store.open_readonly(br_b_id) as b_b, self.assertRaisesRegex(ValueError, "interleaved"):
                session_ops.merge(target, b_b, mode="replay")
            with self.store.open_readonly(br_c_id) as b_c:
                res = session_ops.merge(target, b_c, mode="replay", items_spec="3")
                self.assertEqual(res.merged_items, 2)
                replayed_asst = [it for it in target.transcript.items if isinstance(it, AssistantItem)]
                self.assertEqual(len(replayed_asst), 1)
                self.assertEqual(replayed_asst[0].content, "Step 2")

    def test_repl_merge_opens_branch_readonly_and_rewind_clears_cache_origin_shell(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="parent", shell="bash -c") as parent:
            parent.transcript.append_user("Hello")
            parent.transcript.append_assistant("Hi")
            parent.transcript.save(mark_good=True)
            parent_id = parent.session_id

        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(
            self.store, p_ro, title="branch", shell_name="readonly-seatbelt bash -c"
        ) as br:
            br_id = br.session_id
            br.transcript.append_user("Explore")
            br.transcript.append_assistant("Found answer")
            br.transcript.save(mark_good=True)

        # Keep branch exclusively write-locked (simulating open in another terminal).
        with self.store.open(br_id):
            rt = SessionRuntime.open(
                store=self.store,
                session_id=parent_id,
                provider=ReplayProvider([]),
                shell=PosixBashExecutor(),
            )
            try:
                res = dispatch_slash_command("/merge", br_id, rt)
                self.assertFalse(res.is_error, res.message)
                self.assertIn("Merged", res.message)
            finally:
                asyncio.run(rt.aclose())

        # Rewinding child to turn 1 (item 0) must clear cache_origin_shell too.
        with self.store.open(br_id) as br_rw:
            session_ops.rewind(br_rw, 1)
            self.assertEqual(br_rw.meta.cache_origin_session_id, "")
            self.assertEqual(br_rw.meta.cache_origin_workdir, "")
            self.assertEqual(br_rw.meta.cache_origin_shell, "")


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "btr-test",
        "GIT_AUTHOR_EMAIL": "btr@example.com",
        "GIT_COMMITTER_NAME": "btr-test",
        "GIT_COMMITTER_EMAIL": "btr@example.com",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True, env=env)
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "other.py").write_text("y = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True, env=env)


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "btr-test",
        "GIT_AUTHOR_EMAIL": "btr@example.com",
        "GIT_COMMITTER_NAME": "btr-test",
        "GIT_COMMITTER_EMAIL": "btr@example.com",
    }
    proc = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True, env=env)
    return proc.stdout.strip()


class TestTicket21WorktreeCursorCleanupFanout(unittest.TestCase):
    """Ticket 21: Git worktree cursor integration, cleanup safety, fanout leaks, and git-only lineage."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home = ensure_home(self.root / "home")
        self.repo = self.root / "repo"
        _init_git_repo(self.repo)
        self.store = SessionStore(self.home)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_parent(self, title: str = "parent") -> str:
        with self.store.create(Config(workdir=str(self.repo)), title=title) as parent:
            parent.transcript.append_user("Initial request")
            parent.transcript.append_assistant("Initial answer")
            parent.transcript.save(mark_good=True)
            return parent.session_id

    def test_readme_cli_and_repl_merge_git_apply_cleanup_worktree_on_dirty_branch(self) -> None:
        parent_id = self._create_parent()

        # 1. CLI path: `btr merge <branch> --mode pruned --git-apply --cleanup-worktree`
        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(
            self.store, p_ro, title="cli-dirty", worktree=True
        ) as br:
            br_id = br.session_id
            wt_path = Path(br.meta.worktree_path)
            (wt_path / "app.py").write_text("x = 42\n", encoding="utf-8")
            (wt_path / "untracked.txt").write_text("hello\n", encoding="utf-8")
            br.transcript.append_user("Edit app.py")
            br.transcript.append_assistant("Updated app.py")
            br.transcript.save(mark_good=True)

        rc = branch_cli.cmd_merge(
            [br_id, "--mode", "pruned", "--git-apply", "--cleanup-worktree", "--home", str(self.home)]
        )
        self.assertEqual(rc, 0)
        self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "x = 42\n")
        self.assertEqual((self.repo / "untracked.txt").read_text(encoding="utf-8"), "hello\n")
        self.assertFalse(wt_path.exists())

        # 2. REPL `/merge <branch> --git-apply --cleanup-worktree`
        _git(self.repo, "checkout", "--", "app.py")
        (self.repo / "untracked.txt").unlink()
        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(
            self.store, p_ro, title="repl-dirty", worktree=True
        ) as br2:
            br2_id = br2.session_id
            wt2_path = Path(br2.meta.worktree_path)
            (wt2_path / "other.py").write_text("y = 99\n", encoding="utf-8")
            br2.transcript.append_user("Edit other.py")
            br2.transcript.append_assistant("Updated other.py")
            br2.transcript.save(mark_good=True)

        rt = SessionRuntime.open(
            store=self.store,
            session_id=parent_id,
            provider=ReplayProvider([]),
            shell=PosixBashExecutor(),
        )
        try:
            res = dispatch_slash_command("/merge", f"{br2_id} --git-apply --cleanup-worktree", rt)
            self.assertFalse(res.is_error, res.message)
            self.assertEqual((self.repo / "other.py").read_text(encoding="utf-8"), "y = 99\n")
            self.assertFalse(wt2_path.exists())
        finally:
            asyncio.run(rt.aclose())

    def test_post_commit_cleanup_failure_returns_warning_instead_of_raising(self) -> None:
        parent_id = self._create_parent()
        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(
            self.store, p_ro, title="cleanup-warn", worktree=True
        ) as br:
            br_id = br.session_id
            (Path(br.meta.worktree_path) / "app.py").write_text("x = 7\n", encoding="utf-8")
            br.transcript.append_user("Update")
            br.transcript.append_assistant("Done")
            br.transcript.save(mark_good=True)

        with self.store.open(parent_id) as target, self.store.open_readonly(br_id) as br_ro:
            with mock.patch("btr.session_ops.remove_git_worktree", side_effect=WorktreeError("disk busy")):
                mres = session_ops.merge(
                    target,
                    br_ro,
                    mode="squash",
                    git_action="apply",
                    cleanup_worktree=True,
                )
            self.assertIsNotNone(mres.worktree_cleanup)
            assert mres.worktree_cleanup is not None
            self.assertFalse(mres.worktree_cleanup.removed_worktree)
            self.assertIn("warning:", mres.worktree_cleanup.note)
            self.assertIn("disk busy", mres.worktree_cleanup.note)
            self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "x = 7\n")

    def test_copy_dirty_incremental_and_rebased_git_apply(self) -> None:
        parent_id = self._create_parent()
        # Parent has dirty other.py BEFORE fork --copy-dirty.
        (self.repo / "other.py").write_text("y = 100  # parent dirty\n", encoding="utf-8")

        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(
            self.store, p_ro, title="copy-dirty-branch", worktree=True, copy_dirty=True
        ) as br:
            br_id = br.session_id
            wt = Path(br.meta.worktree_path)
            self.assertTrue(br.meta.git_base_tree)
            self.assertEqual((wt / "other.py").read_text(encoding="utf-8"), "y = 100  # parent dirty\n")
            # Turn 1: child edits ONLY app.py.
            (wt / "app.py").write_text("x = 2\n", encoding="utf-8")
            br.transcript.append_user("Turn 1 edit")
            br.transcript.append_assistant("Edited app.py")
            br.transcript.save(mark_good=True)

        # Merge #1: applies ONLY app.py, zero conflict with parent's dirty other.py!
        with self.store.open(parent_id) as target, self.store.open_readonly(br_id) as br_ro:
            m1 = session_ops.merge(target, br_ro, mode="squash", git_action="apply")
            self.assertIsNotNone(m1.git_result)
            assert m1.git_result is not None
            self.assertEqual(m1.git_result.files_changed, ("app.py",))
            self.assertTrue(m1.git_result.applied_tree)
            self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "x = 2\n")
            self.assertEqual((self.repo / "other.py").read_text(encoding="utf-8"), "y = 100  # parent dirty\n")

        # Turn 2: child edits new file util.py; incremental Merge #2 must NOT replay app.py!
        with self.store.open(br_id) as br:
            wt = Path(br.meta.worktree_path)
            (wt / "util.py").write_text("z = 3\n", encoding="utf-8")
            br.transcript.append_user("Turn 2 edit")
            br.transcript.append_assistant("Added util.py")
            br.transcript.save(mark_good=True)

        with self.store.open(parent_id) as target, self.store.open_readonly(br_id) as br_ro:
            m2 = session_ops.merge(target, br_ro, mode="squash", git_action="apply")
            self.assertTrue(m2.incremental)
            self.assertIsNotNone(m2.git_result)
            assert m2.git_result is not None
            self.assertEqual(m2.git_result.files_changed, ("util.py",))
            self.assertEqual((self.repo / "util.py").read_text(encoding="utf-8"), "z = 3\n")

        # Merge/rebase main scenario: clean parent, commit README.txt on main, branch merges main + edits calc.py.
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-m", "checkpoint")
        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(
            self.store, p_ro, title="merged-main", worktree=True
        ) as br3:
            br3_id = br3.session_id
            wt3 = Path(br3.meta.worktree_path)
            # Parent advances main with README.txt.
            (self.repo / "README.txt").write_text("hello main\n", encoding="utf-8")
            _git(self.repo, "add", "README.txt")
            _git(self.repo, "commit", "-m", "add README on main")
            # Branch merges main and adds calc.py.
            _git(wt3, "merge", "--no-edit", "main")
            (wt3 / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
            br3.transcript.append_user("Merge main and add calc.py")
            br3.transcript.append_assistant("Added calc.py")
            br3.transcript.save(mark_good=True)

        with self.store.open(parent_id) as target, self.store.open_readonly(br3_id) as br3_ro:
            m3 = session_ops.merge(target, br3_ro, mode="squash", git_action="apply")
            self.assertIsNotNone(m3.git_result)
            assert m3.git_result is not None
            self.assertEqual(m3.git_result.files_changed, ("calc.py",))
            self.assertTrue((self.repo / "calc.py").is_file())

    def test_fanout_race_all_fail_and_setup_failure_clean_up_worktrees(self) -> None:
        parent_id = self._create_parent()

        # 1. All-fail --race --cleanup-losers --delete-branch must remove ALL failed worktrees & branches.
        def _failing_provider(*, home: Path, config: object, shell_name: str) -> ReplayProvider:
            return ReplayProvider([TurnResult(text="attempted fix", tool_calls=[], usage=Usage())])

        specs = [
            ForkRunSpec(prompt="try A", title="race-a", worktree=True, verify_cmd="exit 1"),
            ForkRunSpec(prompt="try B", title="race-b", worktree=True, verify_cmd="exit 1"),
        ]
        res = asyncio.run(
            fanout_forks(
                self.store,
                parent_id,
                specs,
                strategy="race",
                cleanup_losers=True,
                delete_branch=True,
                provider_factory=_failing_provider,
            )
        )
        self.assertEqual(res.winner_session_id, "")
        self.assertEqual(len(res.cleaned_worktrees), 2)
        for br_res in res.results:
            self.assertFalse(Path(br_res.worktree_path).exists())
            branches = _git(self.repo, "branch", "--list", br_res.git_branch)
            self.assertEqual(branches, "")

        # 2. Setup failure inside run_fork_headless must remove the newly created worktree & branch.
        def _boom_factory(*, home: Path, config: object, shell_name: str) -> ReplayProvider:
            raise RuntimeError("missing API key during setup")

        before_branches = set(_git(self.repo, "branch", "--format=%(refname:short)").splitlines())
        with self.assertRaisesRegex(RuntimeError, "missing API key"):
            asyncio.run(
                run_fork_headless(
                    self.store,
                    parent_id,
                    ForkRunSpec(prompt="do work", title="setup-fail", worktree=True),
                    provider_factory=_boom_factory,
                )
            )
        after_branches = set(_git(self.repo, "branch", "--format=%(refname:short)").splitlines())
        self.assertEqual(before_branches, after_branches)
        wt_dir = self.home / "worktrees"
        remaining_wts = [p for p in wt_dir.iterdir() if p.is_dir()] if wt_dir.is_dir() else []
        self.assertEqual(remaining_wts, [])

    def test_git_only_records_lineage_in_tree_and_worktree_list(self) -> None:
        parent_id = self._create_parent()
        with self.store.open_readonly(parent_id) as p_ro, session_ops.fork(
            self.store, p_ro, title="git-only-branch", worktree=True
        ) as br:
            br_id = br.session_id
            wt = Path(br.meta.worktree_path)
            (wt / "app.py").write_text("x = 123\n", encoding="utf-8")
            br.transcript.append_user("Fix app.py")
            br.transcript.append_assistant("Fixed app.py")
            br.transcript.save(mark_good=True)

        # Hold an exclusive write lock on parent (simulating live self-forking agent).
        with self.store.open(parent_id):
            gi, err = integrate_branch_git_only(
                self.store,
                parent_id,
                [br_id],
                git_action="apply",
            )
            self.assertEqual(err, "")
            self.assertIsNotNone(gi)
            self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "x = 123\n")

            with MemoryReader(self.store.db_path) as reader:
                tree = reader.session_tree(parent_id, source="btr")
            br_node = tree["nodes"][br_id]
            self.assertTrue(br_node["merged_into"], f"expected merged_into edge, got {br_node}")
            self.assertEqual(br_node["merged_into"][0]["target_id"], parent_id)
            self.assertEqual(br_node["merged_into"][0]["mode"], "git-apply")

            entries = branch_cli._collect_worktree_entries(self.home, self.store)
            matching = [e for e in entries if e["session_id"] == br_id]
            self.assertEqual(len(matching), 1)
            self.assertTrue(matching[0]["merged_into"])

            # Subsequent incremental --git-only --git-apply should apply only the new file.
            (wt / "extra.py").write_text("k = 1\n", encoding="utf-8")
            gi2, err2 = integrate_branch_git_only(
                self.store,
                parent_id,
                [br_id],
                git_action="apply",
                cleanup_worktree=True,
                delete_branch=True,
            )
            self.assertEqual(err2, "")
            self.assertIsNotNone(gi2)
            assert gi2 is not None
            self.assertEqual(gi2.git_result.files_changed, ("extra.py",))
            self.assertFalse(wt.exists())


class TestTicket22SandboxAcpStreamHardening(unittest.TestCase):
    """Ticket 22: Sandbox containment, attachment roots, ACP aliased concurrency, SSE streams, dream partial flush."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home = ensure_home(self.root / "home")
        self.workdir = self.root / "repo"
        self.workdir.mkdir()
        self.store = SessionStore(self.home)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_bwrap_args_and_seatbelt_lock_down_session_state_and_attachments(self) -> None:
        outside_png = self.root / "outside_secret.png"
        outside_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        inside_png = self.workdir / "diagram.png"
        inside_png.write_bytes(b"\x89PNG\r\n\x1a\nreal")
        denied_dir = self.workdir / ".ssh"
        denied_dir.mkdir()
        denied_png = denied_dir / "key.png"
        denied_png.write_bytes(b"\x89PNG\r\n\x1a\nkey")

        with self.store.create(Config(workdir=str(self.workdir)), title="sbx-check") as sess:
            att_file = sess.state_dir / "pending_attachments.jsonl"
            att_file.write_text("", encoding="utf-8")

            # Verify bwrap args re-bind config.toml and .state read-only while keeping pending_attachments writable.
            bwrap_args = build_bwrap_args(
                scratch_dir=sess.session_dir / ".ro_scratch",
                session_dir=sess.session_dir,
                command="echo ok",
                attachments_file=att_file,
            )
            joined = " ".join(bwrap_args)
            self.assertIn(f"--ro-bind {sess.session_dir.resolve() / 'config.toml'}", joined)
            self.assertIn(f"--ro-bind {sess.state_dir.resolve()}", joined)
            self.assertIn(f"--bind {att_file.resolve()}", joined)

            # Verify Seatbelt profile syntax never grants blanket (subpath session_dir).
            profile = build_seatbelt_profile(
                scratch_dir=sess.session_dir / ".ro_scratch",
                session_dir=sess.session_dir,
            )
            self.assertNotIn(f'(subpath "{sess.session_dir.resolve()}")', profile)
            self.assertIn(f'(literal "{sess.session_dir.resolve()}/transcript.json")', profile)

            # Verify ReadOnlyShellExecutor attachment roots + deny_read_paths enforcement in TurnEngine.
            ro_shell = ReadOnlyShellExecutor(
                home=self.home,
                session_dir=sess.session_dir,
                sandbox="unsafe-none",
                user_home=self.workdir,
            )
            eng = TurnEngine(session=sess, provider=ReplayProvider([]), shell=ro_shell)
            att_file.write_text(
                "\n".join(
                    [
                        json.dumps({"path": str(outside_png), "mime_type": "image/png", "size_bytes": 12}),
                        json.dumps({"path": str(denied_png), "mime_type": "image/png", "size_bytes": 12}),
                        json.dumps({"path": str(inside_png), "mime_type": "image/png", "size_bytes": 12}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            consumed = eng._consume_pending_attachments(att_file)
            self.assertEqual([Path(a.path) for a in consumed], [inside_png.resolve()])

            # Verify DreamShellExecutor allows only scratch_dir attachments.
            dream_scratch = self.home / "dreams" / "work" / "dream-att"
            dream_scratch.mkdir(parents=True)
            dream_png = dream_scratch / "chart.png"
            dream_png.write_bytes(b"\x89PNG\r\n\x1a\ndream")
            with MemoryStore(self.store.db_path) as mstore:
                dshell = DreamShellExecutor(
                    home=self.home,
                    dream_id="dream-att",
                    scratch_dir=dream_scratch,
                    session_dir=sess.session_dir,
                    store=mstore,
                    unsafe_no_sandbox=True,
                )
                d_eng = TurnEngine(session=sess, provider=ReplayProvider([]), shell=dshell)
                att_file.write_text(
                    "\n".join(
                        [
                            json.dumps({"path": str(inside_png), "mime_type": "image/png", "size_bytes": 12}),
                            json.dumps({"path": str(dream_png), "mime_type": "image/png", "size_bytes": 12}),
                        ]
                    )
                    + "\n",
                    encoding="utf-8",
                )
                d_consumed = d_eng._consume_pending_attachments(att_file)
                self.assertEqual([Path(a.path) for a in d_consumed], [dream_png.resolve()])

    def test_macos_seatbelt_blocks_config_and_state_writes_while_allowing_transcript_and_scratch(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("macOS Seatbelt live test")
        try:
            backend = resolve_readonly_sandbox_backend("seatbelt")
        except ReadOnlySandboxUnavailableError as exc:
            self.skipTest(str(exc))
        self.assertEqual(backend, "seatbelt")

        async def _run() -> None:
            with self.store.create(Config(workdir=str(self.workdir)), title="seatbelt-live") as sess:
                orig_cfg = (sess.session_dir / "config.toml").read_text(encoding="utf-8")
                ro_shell = ReadOnlyShellExecutor(
                    home=self.home,
                    session_dir=sess.session_dir,
                    sandbox="seatbelt",
                )
                cmd = (
                    f'echo "pwn" > "{sess.session_dir / "config.toml"}" 2>/dev/null; CFG_RC=$?; '
                    f'echo "pwn" > "{sess.state_dir / "meta.json"}" 2>/dev/null; META_RC=$?; '
                    f'echo "pwn" > "{sess.state_dir / "session.lock"}" 2>/dev/null; LOCK_RC=$?; '
                    f'echo "ok" > "$BTR_SCRATCH_DIR/note.txt"; SCR_RC=$?; '
                    f'echo "att" >> "{sess.state_dir / "pending_attachments.jsonl"}"; ATT_RC=$?; '
                    'echo "RESULTS:$CFG_RC:$META_RC:$LOCK_RC:$SCR_RC:$ATT_RC"'
                )
                sr = await ro_shell.run(
                    cmd,
                    cwd=self.workdir,
                    timeout_s=15,
                    out_file=sess.out_dir / "sbx.txt",
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                )
                self.assertIn("RESULTS:1:1:1:0:0", sr.full_text)
                self.assertEqual((sess.session_dir / "config.toml").read_text(encoding="utf-8"), orig_cfg)

        asyncio.run(_run())

    def test_acp_aliased_session_rejects_concurrent_prompts_and_advertises_worktree_hints(self) -> None:
        fork_cmd = next(c for c in _AVAILABLE_COMMANDS if c["name"] == "fork")
        merge_cmd = next(c for c in _AVAILABLE_COMMANDS if c["name"] == "merge")
        self.assertIn("--worktree", fork_cmd["input"]["hint"])
        self.assertIn("--git-apply", merge_cmd["input"]["hint"])
        self.assertIn("--cleanup-worktree", merge_cmd["input"]["hint"])

        in_flight = 0
        max_concurrent = 0
        gate = asyncio.Event()
        started = asyncio.Event()

        class _SlowProvider:
            name = "slow-mock"
            model: str | None = "slow"

            def set_model(self, model: str | None) -> None:
                self.model = model

            def mark_synced(self, item_count: int) -> None:
                pass

            async def step(self, items: Any, *, session_header: str, reset: bool = False) -> TurnResult:
                nonlocal in_flight, max_concurrent
                _ = items, session_header, reset
                in_flight += 1
                max_concurrent = max(max_concurrent, in_flight)
                started.set()
                try:
                    await gate.wait()
                    return TurnResult(text="slow ok", tool_calls=[], usage=Usage())
                finally:
                    in_flight -= 1

            def cancel(self) -> None:
                gate.set()

            async def close(self) -> None:
                pass

            async def cleanup(self) -> None:
                pass

        async def _drive() -> None:
            sent: list[dict[str, Any]] = []
            srv = AcpServer(
                home=self.home,
                provider_factory=lambda **_: _SlowProvider(),
                shell_factory=lambda: PosixBashExecutor(),
                write_line=lambda ln: sent.append(json.loads(ln)),
            )
            try:
                await srv.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
                await srv.handle_line(
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(self.workdir)}})
                )
                s1 = next(m["result"]["sessionId"] for m in sent if m.get("id") == 2)

                # Seed S1 with 1 turn so /fork succeeds.
                gate.set()
                await srv.handle_line(
                    json.dumps({"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": s1, "prompt": [{"type": "text", "text": "seed"}]}})
                )
                await asyncio.gather(*list(srv._active_prompts.values()))

                # Fork S1 -> S2 (S1 slot now aliases Runtime(S2)).
                await srv.handle_line(
                    json.dumps({"jsonrpc": "2.0", "id": 4, "method": "session/prompt", "params": {"sessionId": s1, "prompt": [{"type": "text", "text": "/fork child"}]}})
                )
                await asyncio.gather(*list(srv._active_prompts.values()))
                s2 = next(m["result"]["_meta"]["forkedSessionId"] for m in sent if m.get("id") == 4)

                # Load S2 -> now both S1 and S2 point to Runtime(S2).
                await srv.handle_line(
                    json.dumps({"jsonrpc": "2.0", "id": 5, "method": "session/load", "params": {"sessionId": s2}})
                )

                # Start slow prompt on S1, then send concurrent prompt on alias S2.
                gate.clear()
                started.clear()
                await srv.handle_line(
                    json.dumps({"jsonrpc": "2.0", "id": 6, "method": "session/prompt", "params": {"sessionId": s1, "prompt": [{"type": "text", "text": "slow 1"}]}})
                )
                await asyncio.wait_for(started.wait(), timeout=5.0)
                await srv.handle_line(
                    json.dumps({"jsonrpc": "2.0", "id": 7, "method": "session/prompt", "params": {"sessionId": s2, "prompt": [{"type": "text", "text": "concurrent 2"}]}})
                )
                err_resp = next(m for m in sent if m.get("id") == 7)
                self.assertIn("error", err_resp)
                self.assertIn("already has a prompt in progress", err_resp["error"]["message"])
                self.assertEqual(max_concurrent, 1)

                gate.set()
                await asyncio.gather(*list(srv._active_prompts.values()))
            finally:
                for rt in {id(r): r for r in srv._sessions.values()}.values():
                    await rt.aclose()

        asyncio.run(_drive())

    def test_openai_and_gemini_sse_errors_and_max_tokens_truncation(self) -> None:
        def _sse_client(sse_lines: list[str]) -> httpx.AsyncClient:
            payload = ("\n".join(sse_lines) + "\n\n").encode("utf-8")

            def _handler(request: httpx.Request) -> httpx.Response:
                _ = request
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)

            return httpx.AsyncClient(transport=httpx.MockTransport(_handler))

        async def _run() -> None:
            # 1. OpenAI-compatible HTTP-200 SSE error frame -> ProviderTransientError immediately.
            oa_err = OpenAICompatibleHttpProvider(
                provider_name="openai",
                model="gpt-5.2",
                api_key="sk-test",
                home=self.home,
            )
            oa_err._client = _sse_client(
                ['data: {"error":{"message":"Upstream overloaded","type":"server_error"}}', ""]
            )
            try:
                with self.assertRaises(ProviderTransientError):
                    await oa_err.step([], session_header="session_id: s1")
            finally:
                await oa_err.close()

            # 2. OpenAI-compatible finish_reason="length" -> TurnEngine appends truncation HarnessNote & finishes done.
            oa_len = OpenAICompatibleHttpProvider(
                provider_name="openai",
                model="gpt-5.2",
                api_key="sk-test",
                home=self.home,
            )
            oa_len._client = _sse_client(
                [
                    'data: {"choices":[{"index":0,"delta":{"content":"Halfway answer..."}}]}',
                    "",
                    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}',
                    "",
                    "data: [DONE]",
                ]
            )
            try:
                with self.store.create(Config(workdir=str(self.workdir)), title="oa-trunc") as sess:
                    eng = TurnEngine(session=sess, provider=oa_len, shell=PosixBashExecutor())
                    finished: RunFinishedEvent | None = None
                    async for ev in eng.run_turn("Explain everything"):
                        if isinstance(ev, RunFinishedEvent):
                            finished = ev
                    self.assertIsNotNone(finished)
                    assert finished is not None
                    self.assertEqual(finished.status, "done")
                    self.assertEqual(finished.response, "Halfway answer...")
                    notes = [it.content for it in sess.transcript.items if isinstance(it, HarnessNote)]
                    self.assertIn("[btr] warning: output truncated at max_tokens", notes)
            finally:
                await oa_len.close()

            # 3. Gemini promptFeedback.blockReason -> ProviderRequestError.
            gem_blk = GeminiHttpProvider(api_key="AIza-test", model="gemini-2.5-pro", home=self.home)
            gem_blk._client = _sse_client(
                ['data: {"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"unsafe"}}', ""]
            )
            try:
                with self.assertRaises(ProviderRequestError):
                    await gem_blk.step([], session_header="session_id: s2")
            finally:
                await gem_blk.close()

            # 4. Gemini finishReason="MAX_TOKENS" -> TurnEngine appends truncation HarnessNote & finishes done.
            gem_len = GeminiHttpProvider(api_key="AIza-test", model="gemini-2.5-pro", home=self.home)
            gem_len._client = _sse_client(
                [
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Cut off reply"}]},"finishReason":"MAX_TOKENS"}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":6}}',
                    "",
                ]
            )
            try:
                with self.store.create(Config(workdir=str(self.workdir)), title="gem-trunc") as sess:
                    eng = TurnEngine(session=sess, provider=gem_len, shell=PosixBashExecutor())
                    finished2: RunFinishedEvent | None = None
                    async for ev in eng.run_turn("Long output"):
                        if isinstance(ev, RunFinishedEvent):
                            finished2 = ev
                    self.assertIsNotNone(finished2)
                    assert finished2 is not None
                    self.assertEqual(finished2.status, "done")
                    notes2 = [it.content for it in sess.transcript.items if isinstance(it, HarnessNote)]
                    self.assertIn("[btr] warning: output truncated at max_tokens", notes2)
            finally:
                await gem_len.close()

        asyncio.run(_run())

    def test_dream_partial_flush_preserves_valid_ops_and_cli_misplaced_flag_hint(self) -> None:
        scratch = self.home / "dreams" / "work" / "dream-partial"
        sess_dir = self.home / "sessions" / "dream-partial"
        scratch.mkdir(parents=True)
        sess_dir.mkdir(parents=True)

        with MemoryStore(self.store.db_path) as mstore:
            dshell = DreamShellExecutor(
                home=self.home,
                dream_id="dream-partial",
                scratch_dir=scratch,
                session_dir=sess_dir,
                store=mstore,
                unsafe_no_sandbox=True,
            )
            dshell.ops_file.write_text(
                "\n".join(
                    [
                        json.dumps({"op": "put", "id": "good-one", "kind": "fact", "title": "Good 1", "content": "ok 1"}),
                        json.dumps({"op": "put", "id": "bad-status", "kind": "fact", "status": "bogus", "title": "Bad", "content": "nope"}),
                        json.dumps({"op": "put", "id": "good-two", "kind": "fact", "title": "Good 2", "content": "ok 2"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            summary = dshell.flush_staged_ops()
            self.assertEqual(summary.committed, 2)
            self.assertEqual(summary.upserted, 2)
            self.assertEqual(summary.ids, ("good-one", "good-two"))
            self.assertEqual(len(summary.errors), 1)
            self.assertIn("bogus", summary.errors[0])

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = cli.main(["--provider", "openai", "fork", "some-session"])
        self.assertEqual(rc, 2)
        self.assertIn("place flags after the subcommand", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
