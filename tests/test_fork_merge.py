"""Tests for Ticket 15: Git-like session Fork + Merge (squash & replay) and mem-backed sibling awareness."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

from btr import session_ops
from btr.cli import _run_repl
from btr.config import Config, ensure_home
from btr.memory import MemoryReader
from btr.providers.base import Provider, TurnResult, Usage
from btr.runtime import SessionRuntime
from btr.session import SessionStore
from btr.types import AssistantItem, HarnessNote, ToolResultItem, TranscriptItem, UserItem


class _DummyProvider(Provider):
    name = "mock"

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        return TurnResult(text="Reply", tool_calls=[], usage=Usage())


class TestForkMergeAndSiblings(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = ensure_home(self.root / "home")
        self.workdir = self.root / "work"
        self.workdir.mkdir()
        self.store = SessionStore(self.home)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_fork_records_index_and_squash_merge_isolates_divergence(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="Main Track") as parent:
            parent.transcript.append_user("Shared base prompt")
            parent.transcript.append_assistant("Shared base answer")
            parent.transcript.save(mark_good=True)

            with session_ops.fork(self.store, parent, title="Experiment A") as branch:
                self.assertEqual(branch.meta.parent_id, parent.session_id)
                self.assertEqual(branch.meta.fork_item_index, 2)

                # Both parent and branch advance independently.
                parent.transcript.append_user("Parent turn 2")
                parent.transcript.append_assistant("Parent answer 2")
                parent.transcript.save(mark_good=True)

                branch.transcript.append_user("Try experimental caching")
                branch.transcript.append_assistant(
                    "Benchmarking",
                    [{"id": "c_exp", "name": "shell", "command": "echo bench", "description": "Bench"}],
                )
                branch.transcript.append_tool_result("c_exp", command="echo bench", exit_code=0, output="noisy 999 lines")
                branch.transcript.append_assistant("Experiment A proved 2.1x speedup with LRU cache.")
                branch.transcript.save(mark_good=True)

                res = session_ops.merge(parent, branch, mode="squash")
                self.assertEqual(res.mode, "squash")
                self.assertEqual(res.fork_item_index, 2)
                self.assertEqual(res.merged_items, 4)
                self.assertIn("2.1x speedup", res.summary)

                # Parent gained ONLY 1 concise HarnessNote (no duplicated shared prefix or noisy tool output!).
                self.assertEqual(len(parent.transcript.items), 5)
                merged_note = parent.transcript.items[-1]
                self.assertIsInstance(merged_note, HarnessNote)
                assert isinstance(merged_note, HarnessNote)
                self.assertIn(branch.session_id, merged_note.content)
                self.assertIn("2.1x speedup", merged_note.content)
                self.assertIn(f"mem session {branch.session_id}", merged_note.content)
                self.assertNotIn("noisy 999 lines", merged_note.content)

                # Verify `session_merge` event was recorded in memory.db.
                with MemoryReader(self.home / "memory.db") as reader:
                    rows = reader.query(
                        f"SELECT event_type, payload_json FROM events WHERE session_id = '{parent.session_id}' AND event_type = 'session_merge'"
                    )["rows"]
                self.assertEqual(len(rows), 1)
                payload = json.loads(rows[0][1])
                self.assertEqual(payload["branch_session_id"], branch.session_id)
                self.assertEqual(payload["mode"], "squash")
                self.assertEqual(payload["fork_item_index"], 2)
                self.assertEqual(payload["merged_items"], 4)

    def test_replay_merge_appends_divergence_and_validates_tool_pairing(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="Parent") as parent:
            parent.transcript.append_user("Init")
            parent.transcript.append_assistant("Ready")
            parent.transcript.save(mark_good=True)

            with session_ops.fork(self.store, parent, title="Replay Branch") as branch:
                branch.transcript.append_user("Run check")
                branch.transcript.append_assistant(
                    "Running",
                    [{"id": "c_ok", "name": "shell", "command": "echo ok", "description": "Check"}],
                )
                # Dangling tool call before tool result -> replay merge must reject!
                branch.transcript.save(mark_good=True)
                with self.assertRaises(ValueError) as cm_bad:
                    session_ops.merge(parent, branch, mode="replay")
                self.assertIn("unanswered tool_call", str(cm_bad.exception))

                # Complete the tool call -> replay merge succeeds cleanly!
                branch.transcript.append_tool_result("c_ok", command="echo ok", exit_code=0, output="ok\n")
                branch.transcript.append_assistant("Check passed.")
                branch.transcript.save(mark_good=True)

                res = session_ops.merge(parent, branch, mode="replay")
                self.assertEqual(res.mode, "replay")
                self.assertEqual(res.fork_item_index, 2)
                self.assertEqual(res.merged_items, 4)
                # Parent has [Init, Ready, merge_note, Run check, Running(c_ok), ToolResult(c_ok), Check passed.]
                self.assertEqual(len(parent.transcript.items), 7)
                self.assertEqual(parent.transcript.open_tool_calls(), [])
                self.assertIsInstance(parent.transcript.items[3], UserItem)
                self.assertIsInstance(parent.transcript.items[4], AssistantItem)
                self.assertIsInstance(parent.transcript.items[5], ToolResultItem)

    def test_merge_handles_pruned_target_sibling_branches_and_empty_divergence(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="Root") as root_sess:
            root_sess.transcript.append_user("Base 1")
            root_sess.transcript.append_assistant("Ans 1")
            root_sess.transcript.save(mark_good=True)

            with (
                session_ops.fork(self.store, root_sess, title="Branch 1") as b1,
                session_ops.fork(self.store, root_sess, title="Branch 2") as b2,
            ):
                # Empty divergence raises cleanly.
                with self.assertRaises(ValueError):
                    session_ops.merge(root_sess, b1)

                # Sibling awareness via parent_id in memory.db.
                rel_root = root_sess.related_sessions()
                self.assertEqual({r["session_id"] for r in rel_root["children"]}, {b1.session_id, b2.session_id})
                rel_b1 = b1.related_sessions()
                self.assertEqual([r["session_id"] for r in rel_b1["siblings"]], [b2.session_id])

                # Advance b1 & b2 independently, then merge sibling b2 into b1!
                b1.transcript.append_user("Path 1")
                b1.transcript.append_assistant("Result 1")
                b1.transcript.save(mark_good=True)

                b2.transcript.append_user("Path 2")
                b2.transcript.append_assistant("Result 2 is better")
                b2.transcript.save(mark_good=True)

                sib_res = session_ops.merge(b1, b2, mode="squash")
                self.assertEqual(sib_res.fork_item_index, 2)
                self.assertEqual(sib_res.merged_items, 2)
                self.assertIn("Result 2 is better", sib_res.summary)

                # Prune root_sess completely (lcp == 0), then merge child b2 -> still slices at fork_item_index=2!
                root_sess.replace_transcript(
                    [HarnessNote(id="h_pruned", content="[pruned base]")],
                    reason="Pruned base",
                )
                pruned_res = session_ops.merge(root_sess, b2, mode="squash", summary="Custom takeaway")
                self.assertEqual(pruned_res.fork_item_index, 2)
                self.assertEqual(pruned_res.merged_items, 2)
                self.assertEqual(pruned_res.summary, "Custom takeaway")

    def test_repl_merge_busy_error_and_context_sibling_listing(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), session_id="parent-repl-1", title="Parent") as parent:
            parent.transcript.append_user("Start")
            parent.transcript.append_assistant("Started")
            parent.transcript.save(mark_good=True)
            with session_ops.fork(self.store, parent, title="Child Busy") as child_busy:
                child_busy_id = child_busy.session_id
                child_busy.transcript.append_user("Work on busy")
                child_busy.transcript.append_assistant("Busy finding")
                child_busy.transcript.save(mark_good=True)
            with session_ops.fork(self.store, parent, title="Child Ready") as child_ready:
                child_ready_id = child_ready.session_id
                child_ready.transcript.append_user("Work on ready")
                child_ready.transcript.append_assistant("Ready finding XYZ")
                child_ready.transcript.save(mark_good=True)

        runtime = SessionRuntime.open(
            store=self.store,
            session_id="parent-repl-1",
            provider=_DummyProvider(),
        )
        inputs = iter(
            [
                "/context",
                f"/merge {child_busy_id}",
                f'/merge {child_ready_id} --summary "Adopted XYZ"',
                "/quit",
            ]
        )
        err = io.StringIO()
        out = io.StringIO()
        with (
            self.store.open(child_busy_id),
            mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)),
            mock.patch("btr.cli._setup_readline"),
            contextlib.redirect_stderr(err),
            contextlib.redirect_stdout(out),
        ):
            rc = _run_repl(runtime)

        self.assertEqual(rc, 0)
        err_txt = err.getvalue()
        self.assertIn("children:", err_txt)
        self.assertIn(child_ready_id, err_txt)
        self.assertIn("mem session <id>", err_txt)
        # Ticket 20: `/merge` reads branches read-only (matching `btr merge`), so merging a live locked child succeeds.
        self.assertIn(f"Merged {child_busy_id} (squash, 2 item(s)", err_txt)
        self.assertIn(f"Merged {child_ready_id} (squash, 2 item(s)", err_txt)


if __name__ == "__main__":
    unittest.main()
