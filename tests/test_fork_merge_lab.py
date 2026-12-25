"""Experimental Wave 1+ tests for Fork & Merge audit fixes, rich merge modes, and cache preservation."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from btr import session_ops
from btr.config import Config, ensure_home
from btr.engine import TurnEngine, format_session_header, project_provider_items
from btr.memory import MemoryReader
from btr.models import resolve_model_spec
from btr.providers.base import Provider, TurnResult, Usage
from btr.providers.gemini import build_gemini_request_body
from btr.providers.openai_compat import build_openai_request_body
from btr.session import Session, SessionStore
from btr.shell import PosixBashExecutor
from btr.transcript import TranscriptManager, serialize_items
from btr.types import (
    AssistantItem,
    Attachment,
    HarnessNote,
    ProviderKind,
    ShellKind,
    ToolCall,
    ToolResultItem,
    TranscriptItem,
    UserItem,
)


class _WarmTrackingProvider(Provider):
    """Test provider simulating AgyProvider delta sync & Gemini thought-signature persistence."""

    name = "warm-mock"

    def __init__(self) -> None:
        self.step_calls: list[dict[str, Any]] = []
        self.close_calls: int = 0
        self.synced_len: int = 0

    def mark_synced(self, item_count: int) -> None:
        self.synced_len = item_count

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        delta_len = len(items) if (reset or self.synced_len > len(items)) else (len(items) - self.synced_len)
        self.step_calls.append(
            {
                "reset": reset,
                "item_count": len(items),
                "delta_len": delta_len,
                "synced_before": self.synced_len,
                "session_header": session_header,
                "items": list(items),
            }
        )
        return TurnResult(text=f"Ack #{len(self.step_calls)}", tool_calls=[], usage=Usage())

    async def close(self) -> None:
        self.close_calls += 1
        self.synced_len = 0


class TestWave1ForkMergeHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = ensure_home(self.root / "home")
        self.workdir = self.root / "work"
        self.workdir.mkdir()
        self.store = SessionStore(self.home)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_bug1_branch_prunes_or_deletes_prefix_before_fork_point(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="Root") as parent:
            parent.transcript.append_user("Turn 1")
            parent.transcript.append_assistant(
                "Call 1",
                [ToolCall(id="c_0", name="shell", command="echo 1", description="step 1")],
            )
            parent.transcript.append_tool_result("c_0", command="echo 1", exit_code=0, output="1\n")
            parent.transcript.append_user("Turn 2")
            parent.transcript.append_assistant("Answer 2")
            parent.transcript.save(mark_good=True)

            with session_ops.fork(self.store, parent, title="Pruned Prefix Branch") as branch:
                self.assertEqual(branch.meta.fork_item_index, 5)
                self.assertEqual(len(branch.meta.fork_anchor_ids), 5)

                # Branch deletes items 0..2 from its inherited prefix, then adds 4 post-fork items.
                kept_tail = list(branch.transcript.items[3:])
                branch.replace_transcript(kept_tail, reason="Deleted old turns 0..2")
                branch.transcript.append_user("Post-fork Q1")
                branch.transcript.append_assistant("Post-fork A1")
                branch.transcript.append_user("Post-fork Q2")
                branch.transcript.append_assistant("Post-fork A2")
                branch.transcript.save(mark_good=True)

                res = session_ops.merge(parent, branch, mode="replay")
                # Must slice at index 2 (after Turn 2 / Answer 2), NOT stale index 5!
                self.assertEqual(res.fork_item_index, 2)
                self.assertEqual(res.merged_items, 4)
                user_texts = [it.content for it in parent.transcript.items if isinstance(it, UserItem)]
                self.assertIn("Post-fork Q1", user_texts)
                self.assertIn("Post-fork Q2", user_texts)

            # Branch deletes ALL inherited pre-fork items -> all remaining items are divergence (fork_idx == 0).
            with session_ops.fork(self.store, parent, title="Wiped Prefix Branch") as branch2:
                branch2.replace_transcript([], reason="Cleared inherited prefix")
                branch2.transcript.append_user("Fresh Q")
                branch2.transcript.append_assistant("Fresh A")
                branch2.transcript.save(mark_good=True)

                res2 = session_ops.merge(parent, branch2, mode="replay")
                self.assertEqual(res2.fork_item_index, 0)
                self.assertEqual(res2.merged_items, 2)
                self.assertTrue(
                    any(isinstance(it, AssistantItem) and it.content == "Fresh A" for it in parent.transcript.items)
                )

    def test_grandchild_multi_hop_merge_uses_lca_anchors(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="S0") as s0:
            s0.transcript.append_user("Base Q0")
            s0.transcript.append_assistant("Base A0")
            s0.transcript.save(mark_good=True)

            with session_ops.fork(self.store, s0, title="B1") as b1:
                b1.transcript.append_user("B1 Q1")
                b1.transcript.append_assistant("B1 A1")
                b1.transcript.save(mark_good=True)

                with session_ops.fork(self.store, b1, title="B2") as b2:
                    b2.transcript.append_user("B2 Q2")
                    b2.transcript.append_assistant("B2 A2")
                    b2.transcript.save(mark_good=True)

                    # Even if S0 drops item 0 (making naive LCP == 0), shared anchor Base A0 finds exact LCA!
                    s0.replace_transcript(list(s0.transcript.items[1:]), reason="Pruned Base Q0")

                    diff = session_ops.diff_branch(s0, b2)
                    self.assertEqual(diff.fork_item_index, 2)
                    self.assertEqual(diff.pending_items, 4)  # B1 Q1, B1 A1, B2 Q2, B2 A2

                    # If S0 replays B1 first, merging B2 into S0 only merges B2's incremental slice!
                    session_ops.merge(s0, b1, mode="replay")
                    res_b2 = session_ops.merge(s0, b2, mode="replay")
                    self.assertEqual(res_b2.fork_item_index, 4)
                    self.assertEqual(res_b2.merged_items, 2)
                    self.assertTrue(
                        any(isinstance(it, AssistantItem) and it.content == "B2 A2" for it in s0.transcript.items)
                    )

    def test_bug2_incremental_merge_cursor_force_remap_and_rewind_recovery(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="Main") as parent:
            parent.transcript.append_user("Start")
            parent.transcript.append_assistant("Ready")
            parent.transcript.save(mark_good=True)

            with session_ops.fork(self.store, parent, title="Iterative Branch") as branch:
                branch.transcript.append_user("Wave 1")
                branch.transcript.append_assistant(
                    "Run 1",
                    [ToolCall(id="c_w1", name="shell", command="echo w1", description="w1")],
                )
                branch.transcript.append_tool_result("c_w1", command="echo w1", exit_code=0, output="w1\n")
                branch.transcript.append_assistant("Done wave 1")
                branch.transcript.save(mark_good=True)

                r1 = session_ops.merge(parent, branch, mode="replay")
                self.assertFalse(r1.incremental)
                self.assertEqual(r1.slice_start_index, 2)
                self.assertEqual(r1.merged_items, 4)
                self.assertEqual(len(parent.meta.merged_branches), 1)

                # Immediate re-merge must fail cleanly ("already up to date").
                with self.assertRaises(ValueError) as cm_dup:
                    session_ops.merge(parent, branch, mode="replay")
                self.assertIn("already up to date", str(cm_dup.exception))

                # Branch continues with Wave 2 -> incremental merge slices ONLY Wave 2!
                branch.transcript.append_user("Wave 2")
                branch.transcript.append_assistant("Done wave 2")
                branch.transcript.save(mark_good=True)

                r2 = session_ops.merge(parent, branch, mode="replay")
                self.assertTrue(r2.incremental)
                self.assertEqual(r2.fork_item_index, 2)
                self.assertEqual(r2.slice_start_index, 6)
                self.assertEqual(r2.merged_items, 2)

                # Force re-merge from fork_idx safely remaps colliding item/call IDs (no duplicate call_ids!).
                r_force = session_ops.merge(parent, branch, mode="replay", force=True)
                self.assertFalse(r_force.incremental)
                self.assertEqual(r_force.slice_start_index, 2)
                self.assertGreater(r_force.remapped_ids, 0)
                self.assertEqual(parent.transcript.open_tool_calls(), [])
                call_ids = [
                    tc.id
                    for it in parent.transcript.items
                    if isinstance(it, AssistantItem)
                    for tc in it.tool_calls
                ]
                self.assertEqual(len(call_ids), len(set(call_ids)))

                # If branch rewinds before cursor anchor and takes a new path, merge recovers cleanly.
                session_ops.rewind(branch, 2)  # rewinds Wave 1 & Wave 2 back to Start/Ready
                branch.transcript.append_user("Alt Wave")
                branch.transcript.append_assistant("Alt Answer")
                branch.transcript.save(mark_good=True)

                r_alt = session_ops.merge(parent, branch, mode="squash")
                self.assertFalse(r_alt.incremental)
                self.assertIn("Alt Answer", r_alt.summary)

    def test_bug3_strict_replay_validation_and_meter_stripping(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="Parent") as parent:
            parent.transcript.append_user("Init")
            parent.transcript.append_assistant(
                "Pre-fork call",
                [ToolCall(id="c_pre", name="shell", command="echo pre", description="pre")],
            )
            parent.transcript.append_tool_result("c_pre", command="echo pre", exit_code=0, output="pre\n")
            parent.transcript.append_assistant("Init done")
            parent.transcript.save(mark_good=True)

            # 1. Reject pre-fork orphan ToolResultItem referencing already-answered c_pre!
            with session_ops.fork(self.store, parent, title="Bad Orphan") as b_orphan:
                b_orphan.transcript.append_tool_result("c_pre", command="echo pre", exit_code=0, output="dup\n")
                b_orphan.transcript.save(mark_good=True)
                with self.assertRaises(ValueError) as cm:
                    session_ops.merge(parent, b_orphan, mode="replay")
                self.assertIn("unmatched or duplicate tool result", str(cm.exception))

            # 2. Reject duplicate ToolResultItem for the same call_id inside divergence!
            with session_ops.fork(self.store, parent, title="Bad Dup Result") as b_dup:
                b_dup.transcript.append_assistant(
                    "Calling",
                    [ToolCall(id="c_x", name="shell", command="echo x", description="x")],
                )
                b_dup.transcript.append_tool_result("c_x", command="echo x", exit_code=0, output="1\n")
                b_dup.transcript.append_tool_result("c_x", command="echo x", exit_code=0, output="2\n")
                b_dup.transcript.save(mark_good=True)
                with self.assertRaises(ValueError):
                    session_ops.merge(parent, b_dup, mode="replay")

            # 3. Strip noisy [btr] turn meter notes by default in replay mode!
            with session_ops.fork(self.store, parent, title="With Meters") as b_meter:
                b_meter.transcript.append_user("Check")
                b_meter.transcript.append_assistant("Checked")
                b_meter.transcript.append_harness_note(
                    "[btr] turn 2 | context 12,000 tokens | total in 20,000 (cached 10,000, 50%) out 400 | 0.4 min elapsed"
                )
                b_meter.transcript.save(mark_good=True)

                res_strip = session_ops.merge(parent, b_meter, mode="replay")
                self.assertEqual(res_strip.stripped_meters, 1)
                self.assertEqual(res_strip.merged_items, 2)
                self.assertFalse(
                    any(
                        isinstance(it, HarnessNote) and "[btr] turn 2 | context" in it.content
                        for it in parent.transcript.items
                    )
                )

    def test_pruned_replay_compacts_bulky_outputs_and_preserves_reasoning(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="Parent") as parent:
            parent.transcript.append_user("Start")
            parent.transcript.append_assistant("Go")
            parent.transcript.save(mark_good=True)

            with session_ops.fork(self.store, parent, title="Noisy Debug") as branch:
                branch.transcript.append_user("Run full test matrix")
                branch.transcript.append_assistant(
                    "Running quick check then full suite",
                    [
                        ToolCall(id="c_small", name="shell", command="echo ok", description="small"),
                        ToolCall(id="c_big", name="shell", command="pytest -vv", description="big"),
                    ],
                )
                branch.transcript.append_tool_result("c_small", command="echo ok", exit_code=0, output="ok\n")
                big_log = "FAILED tests/test_core.py::test_timeout\n" + ("debug log line 1234567890\n" * 500)
                branch.transcript.append_tool_result(
                    "c_big",
                    command="pytest -vv",
                    exit_code=1,
                    output=big_log,
                    output_path="/tmp/t002_c2.txt",
                    attachments=(Attachment(path="/tmp/shot.png", mime_type="image/png", size_bytes=123),),
                )
                branch.transcript.append_assistant("Root cause: timeout was 1s instead of 10s in config.")
                branch.transcript.save(mark_good=True)

                diff = session_ops.diff_branch(parent, branch)
                self.assertTrue(diff.replay_valid)
                self.assertLess(diff.est_tokens_squash, diff.est_tokens_pruned)
                self.assertLess(diff.est_tokens_pruned, diff.est_tokens_replay)
                # Pruned replay should save > 70% tokens compared to full replay!
                self.assertLess(diff.est_tokens_pruned, diff.est_tokens_replay * 0.3)

                res = session_ops.merge(parent, branch, mode="pruned")
                self.assertEqual(res.mode, "pruned")
                self.assertEqual(res.pruned_tool_outputs, 1)
                self.assertEqual(parent.transcript.open_tool_calls(), [])

                tool_items = [it for it in parent.transcript.items if isinstance(it, ToolResultItem)]
                by_call = {it.call_id: it for it in tool_items}
                self.assertEqual(by_call["c_small"].output, "ok\n")
                self.assertIn("[pruned during merge from", by_call["c_big"].output)
                self.assertIn("/tmp/t002_c2.txt", by_call["c_big"].output)
                self.assertIn("FAILED tests/test_core.py::test_timeout", by_call["c_big"].output)
                self.assertEqual(by_call["c_big"].attachments, ())

    def test_cherry_pick_auto_closes_tool_pairs_and_dry_run_is_side_effect_free(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="Parent") as parent:
            parent.transcript.append_user("Base")
            parent.transcript.append_assistant("Base reply")
            parent.transcript.save(mark_good=True)

            with session_ops.fork(self.store, parent, title="Multi-Step") as branch:
                # Divergence indices: 0=u1, 1=a1(c1,c2), 2=t(c1), 3=t(c2), 4=a1_final, 5=u2, 6=a2
                branch.transcript.append_user("Step 1")
                branch.transcript.append_assistant(
                    "Running 2 tools",
                    [
                        ToolCall(id="c1", name="shell", command="echo 1", description="1"),
                        ToolCall(id="c2", name="shell", command="echo 2", description="2"),
                    ],
                )
                branch.transcript.append_tool_result("c1", command="echo 1", exit_code=0, output="one\n")
                branch.transcript.append_tool_result("c2", command="echo 2", exit_code=0, output="two\n")
                branch.transcript.append_assistant("Step 1 complete")
                branch.transcript.append_user("Step 2 noise")
                branch.transcript.append_assistant("Step 2 dead end")
                branch.transcript.save(mark_good=True)

                # Dry-run mutates nothing!
                before_len = len(parent.transcript.items)
                dry = session_ops.merge(parent, branch, mode="replay", items_spec="2", dry_run=True)
                self.assertTrue(dry.dry_run)
                # Selecting index 2 (t(c1)) auto-closes to {1 (a1), 2 (t(c1)), 3 (t(c2))} -> 3 items!
                self.assertEqual(dry.merged_items, 3)
                self.assertEqual(len(parent.transcript.items), before_len)
                self.assertEqual(parent.meta.merged_branches, ())

                # Apply cherry-pick of index 1 + 4 -> auto-closes to {1, 2, 3, 4} (excludes Step 2 dead end!)
                picked = session_ops.merge(parent, branch, mode="replay", items_spec="1,4")
                self.assertEqual(picked.merged_items, 4)
                self.assertEqual(parent.transcript.open_tool_calls(), [])
                self.assertFalse(
                    any(isinstance(it, UserItem) and "Step 2 noise" in it.content for it in parent.transcript.items)
                )
                # Cherry-pick does not advance the full merge cursor.
                self.assertEqual(parent.meta.merged_branches, ())

    def test_merge_many_fan_in_squash_and_skip_empty_branches(self) -> None:
        with self.store.create(Config(workdir=str(self.workdir)), title="Coordinator") as root:
            root.transcript.append_user("Evaluate caching strategies")
            root.transcript.append_assistant("Let's branch and test options.")
            root.transcript.save(mark_good=True)

            with (
                session_ops.fork(self.store, root, title="LRU") as b1,
                session_ops.fork(self.store, root, title="LFU") as b2,
                session_ops.fork(self.store, root, title="Idle") as b3,
            ):
                b1.transcript.append_user("Test LRU")
                b1.transcript.append_assistant("LRU achieved 91% hit rate, 12MB RAM.")
                b1.transcript.save(mark_good=True)

                b2.transcript.append_user("Test LFU")
                b2.transcript.append_assistant("LFU achieved 94% hit rate, 18MB RAM.")
                b2.transcript.save(mark_good=True)

                multi = session_ops.merge_many(root, [b1, b2, b3], mode="squash")
                self.assertEqual([r.branch_session_id for r in multi.merged], [b1.session_id, b2.session_id])
                self.assertEqual(multi.skipped, ((b3.session_id, "no new turns after fork point"),))
                self.assertEqual(len(root.transcript.items), 3)  # Single fan-in comparative HarnessNote!
                synth = root.transcript.items[-1]
                self.assertIsInstance(synth, HarnessNote)
                assert isinstance(synth, HarnessNote)
                self.assertIn("LRU achieved 91%", synth.content)
                self.assertIn("LFU achieved 94%", synth.content)
                self.assertEqual({c.branch_session_id for c in root.meta.merged_branches}, {b1.session_id, b2.session_id})

                # Second fan-in raises cleanly because all branches are up to date.
                with self.assertRaises(ValueError):
                    session_ops.merge_many(root, [b1, b2], mode="squash")

                with MemoryReader(self.home / "memory.db") as reader:
                    rows = reader.query(
                        f"SELECT payload_json FROM events WHERE session_id = '{root.session_id}' AND event_type = 'session_merge'"
                    )["rows"]
                self.assertEqual(len(rows), 1)
                payload = json.loads(rows[0][0])
                self.assertTrue(payload["fan_in"])
                self.assertEqual(payload["branch_session_ids"], [b1.session_id, b2.session_id])

    def test_append_only_merge_keeps_turn_engine_provider_warm(self) -> None:
        async def _drive() -> None:
            provider = _WarmTrackingProvider()
            shell = PosixBashExecutor()
            with self.store.create(Config(workdir=str(self.workdir)), title="Warm Parent") as parent:
                engine = TurnEngine(session=parent, provider=provider, shell=shell)

                # Turn 1: initial provider call resets warm state as expected.
                async for _ev in engine.run_turn("Hello parent"):
                    pass
                self.assertEqual(len(provider.step_calls), 1)
                self.assertTrue(provider.step_calls[0]["reset"])
                self.assertEqual(provider.close_calls, 0)

                # Fork branch, do work, and merge back into parent (append-only!).
                with session_ops.fork(self.store, parent, title="Side Probe") as branch:
                    branch.transcript.append_user("Investigate bug")
                    branch.transcript.append_assistant("Found race condition in lock cleanup.")
                    branch.transcript.save(mark_good=True)
                    session_ops.merge(parent, branch, mode="squash")

                # Turn 2 after append-only merge: provider MUST stay warm (no close, reset=False, delta-only!).
                async for _ev in engine.run_turn("Apply the fix from the merged branch"):
                    pass
                self.assertEqual(len(provider.step_calls), 2)
                self.assertEqual(provider.close_calls, 0)
                self.assertFalse(provider.step_calls[1]["reset"])
                # Delta = [turn1_meter, merge_note, user_prompt_2] = 3 items (prefix NOT resent!).
                self.assertEqual(provider.step_calls[1]["delta_len"], 3)

                # Turn 3 after destructive rewind: provider MUST close & reset!
                session_ops.rewind(parent, 2)
                async for _ev in engine.run_turn("Try a completely different approach"):
                    pass
                self.assertEqual(len(provider.step_calls), 3)
                self.assertEqual(provider.close_calls, 1)
                self.assertTrue(provider.step_calls[2]["reset"])

        asyncio.run(_drive())



class TestWave2PrefixCachePreservingFork(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = ensure_home(self.root / "home")
        self.workdir = self.root / "work"
        self.workdir.mkdir()
        self.store = SessionStore(self.home)
        self.shell = PosixBashExecutor()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _seed_parent_history(self, parent: Any, turns: int = 4) -> None:
        for i in range(turns):
            parent.transcript.append_user(f"Parent task step {i}: inspect module_{i}.py")
            parent.transcript.append_assistant(
                f"Checking module_{i}.py",
                [ToolCall(id=f"c_p{i}", name="shell", command=f"cat module_{i}.py", description=f"Read {i}")],
            )
            parent.transcript.append_tool_result(
                f"c_p{i}",
                command=f"cat module_{i}.py",
                exit_code=0,
                output=f"def fn_{i}():\n" + ("    x = 1\n" * 60),
            )
            parent.transcript.append_assistant(f"Analyzed module_{i}.py successfully.")
        parent.transcript.save(mark_good=True)

    def test_zero_cost_fork_byte_identical_prefix_across_gemini_openai_and_agy(self) -> None:
        openai_spec = resolve_model_spec("openai", "gpt-5.4")
        with self.store.create(Config(workdir=str(self.workdir)), title="Large Context Session") as parent:
            self._seed_parent_history(parent, turns=4)
            parent_hdr = format_session_header(parent, self.shell)
            parent_items = project_provider_items(parent, self.shell, parent.transcript.items)

            parent_gem = build_gemini_request_body(parent_items, session_header=parent_hdr)
            parent_oai = build_openai_request_body(parent_items, spec=openai_spec, session_header=parent_hdr)
            parent_agy = parent_hdr.rstrip() + "\n\n" + serialize_items(parent_items)

            # A/B: Cache-preserving fork (default) vs naive fork (preserve_cache=False)
            with (
                session_ops.fork(self.store, parent, title="Cached Fork", preserve_cache=True) as cached_fork,
                session_ops.fork(self.store, parent, title="Naive Fork", preserve_cache=False) as naive_fork,
            ):
                for br in (cached_fork, naive_fork):
                    br.transcript.append_user("Explore hypothesis A")
                    br.transcript.save(mark_good=True)

                # --- Cached Fork ---
                cf_hdr = format_session_header(cached_fork, self.shell)
                cf_items = project_provider_items(cached_fork, self.shell, cached_fork.transcript.items)
                cf_gem = build_gemini_request_body(cf_items, session_header=cf_hdr)
                cf_oai = build_openai_request_body(cf_items, spec=openai_spec, session_header=cf_hdr)
                cf_agy = cf_hdr.rstrip() + "\n\n" + serialize_items(cf_items)

                # 1. Gemini: identical systemInstruction, tools, AND full parent contents prefix!
                self.assertEqual(cf_gem["systemInstruction"], parent_gem["systemInstruction"])
                self.assertEqual(cf_gem["tools"], parent_gem["tools"])
                self.assertEqual(cf_gem["contents"][: len(parent_gem["contents"])], parent_gem["contents"])

                # 2. OpenAI-compat: identical system message, identical message prefix, AND shared prompt_cache_key!
                self.assertEqual(cf_oai["messages"][: len(parent_oai["messages"])], parent_oai["messages"])
                self.assertEqual(cf_oai["prompt_cache_key"], parent_oai["prompt_cache_key"])
                self.assertEqual(cf_oai["prompt_cache_key"], parent.session_id)

                # 3. Agy: exact byte-for-byte string prefix match!
                self.assertTrue(cf_agy.startswith(parent_agy))
                # Child's actual session_id & transcript_path ARE announced in the virtual boundary note!
                self.assertIn(f"session_id: {cached_fork.session_id}", cf_agy)
                self.assertIn(str(cached_fork.transcript.path), cf_agy)
                # Transcript.json itself stays clean (no virtual fork note stored on disk!).
                self.assertFalse(
                    any(
                        isinstance(it, HarnessNote) and "forked from session" in it.content
                        for it in cached_fork.transcript.items
                    )
                )

                # --- Naive Fork (preserve_cache=False) busts cache right at systemInstruction / byte 0 ---
                nf_hdr = format_session_header(naive_fork, self.shell)
                nf_items = project_provider_items(naive_fork, self.shell, naive_fork.transcript.items)
                nf_gem = build_gemini_request_body(nf_items, session_header=nf_hdr)
                nf_oai = build_openai_request_body(nf_items, spec=openai_spec, session_header=nf_hdr)
                nf_agy = nf_hdr.rstrip() + "\n\n" + serialize_items(nf_items)

                self.assertNotEqual(nf_gem["systemInstruction"], parent_gem["systemInstruction"])
                self.assertNotEqual(nf_oai["messages"][0], parent_oai["messages"][0])
                self.assertNotEqual(nf_oai["prompt_cache_key"], parent_oai["prompt_cache_key"])
                self.assertFalse(nf_agy.startswith(parent_agy))

    def test_grandchild_fork_preserves_full_parent_and_root_prefix(self) -> None:
        openai_spec = resolve_model_spec("openai", "gpt-5.4")
        with self.store.create(Config(workdir=str(self.workdir)), title="S0") as s0:
            self._seed_parent_history(s0, turns=2)
            with session_ops.fork(self.store, s0, title="B1") as b1:
                b1.transcript.append_user("B1 exploration")
                b1.transcript.append_assistant("B1 findings")
                b1.transcript.save(mark_good=True)

                b1_hdr = format_session_header(b1, self.shell)
                b1_items = project_provider_items(b1, self.shell, b1.transcript.items)
                b1_oai = build_openai_request_body(b1_items, spec=openai_spec, session_header=b1_hdr)
                b1_agy = b1_hdr.rstrip() + "\n\n" + serialize_items(b1_items)

                with session_ops.fork(self.store, b1, title="B2") as b2:
                    b2.transcript.append_user("B2 deep dive")
                    b2.transcript.save(mark_good=True)

                    b2_hdr = format_session_header(b2, self.shell)
                    b2_items = project_provider_items(b2, self.shell, b2.transcript.items)
                    b2_oai = build_openai_request_body(b2_items, spec=openai_spec, session_header=b2_hdr)
                    b2_agy = b2_hdr.rstrip() + "\n\n" + serialize_items(b2_items)

                    # Grandchild B2 inherits BOTH S0 and B1 prefixes byte-for-byte!
                    self.assertEqual(b2_hdr, b1_hdr)
                    self.assertEqual(b2_oai["prompt_cache_key"], s0.session_id)
                    self.assertEqual(b2_oai["messages"][: len(b1_oai["messages"])], b1_oai["messages"])
                    self.assertTrue(b2_agy.startswith(b1_agy))
                    self.assertIn(f"session_id: {b2.session_id}", b2_agy)

    def test_turn_engine_mark_synced_exact_with_virtual_fork_boundary_and_edit_fallback(self) -> None:
        async def _drive() -> None:
            provider = _WarmTrackingProvider()
            with self.store.create(Config(workdir=str(self.workdir)), title="Root") as parent:
                parent.transcript.append_user("Root prompt")
                parent.transcript.append_assistant("Root answer")
                parent.transcript.save(mark_good=True)

                with session_ops.fork(self.store, parent, title="Forked Worker") as child:
                    engine = TurnEngine(session=child, provider=provider, shell=self.shell)

                    # Turn 1 on fork: receives [Root prompt, Root answer, virtual_fork_note, Child turn 1]
                    async for _ev in engine.run_turn("Child turn 1"):
                        pass
                    c1 = provider.step_calls[0]
                    self.assertIn(f"session_id: {parent.session_id}", c1["session_header"])
                    self.assertEqual(c1["item_count"], 4)  # 2 inherited + 1 virtual fork note + 1 user prompt
                    self.assertEqual(provider.synced_len, 5)  # +1 assistant reply = 5 projected items

                    # Turn 2 on fork: delta must be EXACTLY [turn1_meter, Child turn 2] = 2 items!
                    async for _ev in engine.run_turn("Child turn 2"):
                        pass
                    c2 = provider.step_calls[1]
                    self.assertFalse(c2["reset"])
                    self.assertEqual(c2["delta_len"], 2)

                    # If child deletes item 0 (destroying inherited prefix), header falls back cleanly to child's own ID!
                    child.replace_transcript(list(child.transcript.items[1:]), reason="Dropped item 0")
                    fallback_hdr = format_session_header(child, self.shell)
                    self.assertIn(f"session_id: {child.session_id}", fallback_hdr)
                    self.assertEqual(
                        len(project_provider_items(child, self.shell, child.transcript.items)),
                        len(child.transcript.items),
                    )

        asyncio.run(_drive())

class TestWave3DagSlashAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / "btr_home"
        self.workdir = self.tmp / "repo"
        self.workdir.mkdir()
        self.store = SessionStore(self.home)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _cfg(self) -> Config:
        return Config(workdir=str(self.workdir), provider=ProviderKind.GEMINI, shell=ShellKind.BASH)

    def _seed_parent(self, sid: str = "root-1", title: str = "Root Investigation") -> str:
        with self.store.create(self._cfg(), session_id=sid, title=title) as s:
            s.transcript.append_user("Investigate auth caching")
            s.transcript.append_assistant("Read auth.py and found token store.")
            s.transcript.save(mark_good=True)
            s.sync_memory_session()
        return sid

    def test_session_tree_dag_merge_badges_and_cycle_safety(self) -> None:
        from btr.memory import MemoryReader, build_session_tree, format_session_tree

        root_id = self._seed_parent()
        with self.store.open(root_id) as root:
            with session_ops.fork(self.store, root, title="Try JWT") as b1:
                b1_id = b1.session_id
                b1.transcript.append_user("Test JWT")
                b1.transcript.append_assistant("JWT works cleanly", tool_calls=(ToolCall(id="c_j", name="shell", command="pytest", description="run pytest"),))
                b1.transcript.append_tool_result("c_j", command="pytest", exit_code=0, output="X" * 900)
                b1.transcript.append_assistant("JWT verified")
                b1.transcript.save(mark_good=True)
                with session_ops.fork(self.store, b1, title="JWT Clock Skew") as g1:
                    g1_id = g1.session_id
                    g1.transcript.append_user("Check clock skew")
                    g1.transcript.append_assistant("30s leeway handles drift")
                    g1.transcript.save(mark_good=True)
            with session_ops.fork(self.store, root, title="Try Cookies") as b2:
                b2_id = b2.session_id
                b2.transcript.append_user("Test Cookies")
                b2.transcript.append_assistant("Cookies need CSRF")
                b2.transcript.save(mark_good=True)

            with self.store.open(b1_id) as b1:
                session_ops.merge(root, b1, mode="pruned")

            tree = root.session_tree()
            rendered = format_session_tree(tree, current_session_id=root_id)

        self.assertIn(root_id, rendered)
        self.assertIn(b1_id, rendered)
        self.assertIn(g1_id, rendered)
        self.assertIn(b2_id, rendered)
        self.assertIn("✓ merged (pruned)", rendered)
        self.assertIn("(unmerged)", rendered)
        self.assertIn("cache", rendered)

        # Read-only MemoryReader returns the same tree starting from a leaf grandchild!
        with MemoryReader(self.store.db_path) as reader:
            leaf_tree = reader.session_tree(g1_id)
        self.assertEqual(leaf_tree["roots"], [root_id])
        self.assertEqual(leaf_tree["total_nodes"], 4)

        # Cycle safety in build_session_tree & format_session_tree
        cycle_rows = {
            "a": {
                "source": "btr", "session_id": "a", "cwd": "", "title": "A", "model": "",
                "parent_id": "b", "started_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z", "meta_json": "{}",
            },
            "b": {
                "source": "btr", "session_id": "b", "cwd": "", "title": "B", "model": "",
                "parent_id": "a", "started_at": "2026-01-01T00:00:01Z", "updated_at": "2026-01-01T00:00:01Z", "meta_json": "{}",
            },
        }
        def fake_fetch(sql: str, params: Any) -> list[dict[str, Any]]:
            if "session_id = ?" in sql:
                row = cycle_rows.get(str(params[1]))
                return [row] if row else []
            if "parent_id = ?" in sql:
                return [r for r in cycle_rows.values() if r["parent_id"] == params[1]]
            return list(cycle_rows.values())

        cyc_tree = build_session_tree(fake_fetch, session_id="a")
        self.assertEqual(cyc_tree["total_nodes"], 2)
        cyc_rendered = format_session_tree(cyc_tree, current_session_id="a")
        self.assertIn("a", cyc_rendered)

    def test_slash_commands_parsers_and_dispatch(self) -> None:
        from btr.commands import (
            dispatch_slash_command,
            parse_diff_args,
            parse_fork_args,
            parse_merge_args,
        )
        from btr.runtime import SessionRuntime

        # Parser unit checks
        fa = parse_fork_args("My Branch's Name --no-cache")
        self.assertEqual(fa.title, "My Branch's Name")
        self.assertFalse(fa.preserve_cache)
        with self.assertRaises(ValueError):
            parse_fork_args("--bogus")

        da = parse_diff_args("branch-x --force")
        self.assertEqual(da.branch_query, "branch-x")
        self.assertTrue(da.force)

        ma = parse_merge_args("b1 --pruned --items 0:2 --dry-run --force")
        self.assertEqual(ma.mode, "pruned")
        self.assertFalse(ma.replay)
        self.assertEqual(ma.items_spec, "0:2")
        self.assertTrue(ma.dry_run)
        self.assertTrue(ma.force)

        ma_fan = parse_merge_args('b1 b2 --mode squash --summary "Compare"')
        self.assertEqual(ma_fan.all_branch_queries, ("b1", "b2"))
        self.assertEqual(ma_fan.summary, "Compare")

        with self.assertRaises(ValueError):
            parse_merge_args("b1 --replay --pruned")
        with self.assertRaises(ValueError):
            parse_merge_args("b1 b2 --items 0:1")

        # End-to-end slash dispatch
        root_id = self._seed_parent("slash-root", "Slash Root")
        with self.store.open(root_id) as root:
            with session_ops.fork(self.store, root, title="Exp A") as b1:
                b1_id = b1.session_id
                b1.transcript.append_user("Check A")
                b1.transcript.append_assistant("Running A", tool_calls=(ToolCall(id="c_a", name="shell", command="echo A", description="echo A"),))
                b1.transcript.append_tool_result("c_a", command="echo A", exit_code=0, output="A" * 1200)
                b1.transcript.append_assistant("Result A: fast")
                b1.transcript.save(mark_good=True)
            with session_ops.fork(self.store, root, title="Exp B") as b2:
                b2_id = b2.session_id
                b2.transcript.append_user("Check B")
                b2.transcript.append_assistant("Result B: compact")
                b2.transcript.save(mark_good=True)

        prov = _WarmTrackingProvider()
        rt = SessionRuntime.open(store=self.store, session_id=root_id, provider=prov, provider_factory=lambda **_kw: _WarmTrackingProvider())
        try:
            diff_res = dispatch_slash_command("/diff", b1_id, rt)
            self.assertFalse(diff_res.is_error, diff_res.message)
            self.assertIn("Budgets:", diff_res.message)
            self.assertIn("[0] user", diff_res.message)

            dry_res = dispatch_slash_command("/merge", f"{b1_id} --pruned --dry-run", rt)
            self.assertFalse(dry_res.is_error, dry_res.message)
            self.assertIn("[dry-run] Would merge", dry_res.message)
            assert rt.session is not None
            self.assertEqual(len(rt.session.transcript.items), 2)  # untouched by dry-run

            pruned_res = dispatch_slash_command("/merge", f"{b1_id} --pruned", rt)
            self.assertFalse(pruned_res.is_error, pruned_res.message)
            self.assertIn("pruned", pruned_res.message)

            fan_res = dispatch_slash_command("/merge", f'{b1_id} {b2_id} --summary "Fan-in"', rt)
            self.assertFalse(fan_res.is_error, fan_res.message)
            self.assertIn("skipped", fan_res.message)  # b1 already up to date, b2 merged!
            self.assertIn(b2_id, fan_res.message)

            ctx_res = dispatch_slash_command("/context", "", rt)
            self.assertIn("merged:", ctx_res.message)
            self.assertIn(b1_id, ctx_res.message)

            tree_res = dispatch_slash_command("/tree", "", rt)
            self.assertIn("✓ merged (pruned)", tree_res.message)
            self.assertIn("✓ merged (squash)", tree_res.message)

            fk_cold = dispatch_slash_command("/fork", "Cold Child --no-cache", rt)
            self.assertFalse(fk_cold.is_error, fk_cold.message)
            self.assertIsNotNone(fk_cold.new_runtime)
            assert fk_cold.new_runtime is not None and fk_cold.new_runtime.session is not None
            self.assertEqual(fk_cold.new_runtime.session.meta.cache_origin_session_id, "")
            self.assertEqual(fk_cold.new_runtime.title, "Cold Child")
            asyncio.run(fk_cold.new_runtime.aclose())
        finally:
            asyncio.run(rt.aclose())

    def test_cli_fork_diff_merge_tree_and_live_self_fork_mid_tool_call(self) -> None:
        from btr.cli import main as btr_main

        root_id = self._seed_parent("cli-root", "CLI Root")

        # Simulate an ACTIVE locked parent session mid-tool-call (agent self-forking via bash!).
        with self.store.open(root_id) as live_parent:
            live_parent.transcript.append_user("Run self-fork experiment")
            live_parent.transcript.append_assistant(
                "Forking myself via CLI",
                tool_calls=(ToolCall(id="c_inflight", name="shell", command="btr fork --json", description="self fork"),),
            )
            live_parent.transcript.save(mark_good=True)

            # 1. `btr fork` succeeds WITHOUT SessionBusy even while live_parent holds SessionLock!
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = btr_main(["--home", str(self.home), "fork", root_id, "--title", "Self Fork", "--json"])
            self.assertEqual(rc, 0, err.getvalue())
            fork_info = json.loads(out.getvalue())
            child_id = fork_info["session_id"]
            self.assertEqual(fork_info["parent_id"], root_id)
            self.assertTrue(fork_info["cache_shared"])
            self.assertEqual(fork_info["cache_origin_session_id"], root_id)

            # Parent transcript on disk must remain untouched (still 4 items, open call intact).
            self.assertEqual(len(live_parent.transcript.items), 4)

            # Child copy has the synthetic closing ToolResultItem at index 4 (API-valid!) and fork@5.
            with self.store.open(child_id) as child:
                self.assertEqual(len(child.transcript.items), 5)
                self.assertEqual(child.meta.fork_item_index, 5)
                self.assertIsInstance(child.transcript.items[4], ToolResultItem)
                assert isinstance(child.transcript.items[4], ToolResultItem)
                self.assertEqual(child.transcript.items[4].call_id, "c_inflight")

                # Child executes its own investigation turn.
                child.transcript.append_user("Explore hypothesis H1")
                child.transcript.append_assistant("Hypothesis H1 confirmed with O(1) lookup.")
                child.transcript.save(mark_good=True)

            # 2. `btr diff` also works lock-free while live_parent is STILL open!
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = btr_main(["--home", str(self.home), "diff", child_id, "--json"])
            self.assertEqual(rc, 0, err.getvalue())
            diff_info = json.loads(out.getvalue())
            self.assertEqual(diff_info["branch_session_id"], child_id)
            self.assertEqual(diff_info["fork_item_index"], 5)
            self.assertEqual(diff_info["pending_items"], 2)  # Synthetic ToolResultItem NOT in divergence!
            self.assertTrue(diff_info["replay_valid"])

            # Live parent finishes its own tool call with the real ToolResultItem.
            live_parent.transcript.append_tool_result("c_inflight", command="btr fork --json", exit_code=0, output=f"forked {child_id}")
            live_parent.transcript.save(mark_good=True)

        # 3. `btr merge` (dry-run then real replay) merges ONLY the child's 2 new items (no synthetic ToolResult leak!).
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = btr_main(["--home", str(self.home), "merge", child_id, "--replay", "--dry-run", "--json"])
        self.assertEqual(rc, 0, err.getvalue())
        dry_info = json.loads(out.getvalue())
        self.assertTrue(dry_info["dry_run"])
        self.assertEqual(dry_info["merged_items"], 2)

        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = btr_main(["--home", str(self.home), "merge", child_id, "--replay", "--json"])
        self.assertEqual(rc, 0, err.getvalue())
        merge_info = json.loads(out.getvalue())
        self.assertEqual(merge_info["target_session_id"], root_id)
        self.assertEqual(merge_info["merged_items"], 2)

        # Verify parent has zero duplicate `c_inflight` tool results!
        with self.store.open_readonly(root_id) as ro_parent:
            inflight_results = [
                it for it in ro_parent.transcript.items
                if isinstance(it, ToolResultItem) and it.call_id == "c_inflight"
            ]
            self.assertEqual(len(inflight_results), 1)
            with self.assertRaises(RuntimeError):
                ro_parent.save_state()

        # 4. `btr tree` renders the merged edge cleanly!
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = btr_main(["--home", str(self.home), "tree", root_id])
        self.assertEqual(rc, 0, err.getvalue())
        tree_txt = out.getvalue()
        self.assertIn(root_id, tree_txt)
        self.assertIn(child_id, tree_txt)
        self.assertIn("✓ merged (replay)", tree_txt)



class TestWave4HeadlessFanoutAndReadOnlySandbox(unittest.TestCase):
    """Wave 4 tests: ReadOnlyShellExecutor, cache-preserving --readonly forks, BTR_DEPTH guard, fanout/race, CLI."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home = self.root / "btr_home"
        self.workdir = self.root / "repo"
        self.workdir.mkdir(parents=True)
        (self.workdir / "README.md").write_text("hello from repo\n", encoding="utf-8")
        self.store = SessionStore(self.home)
        self.cfg = Config(workdir=str(self.workdir), provider=ProviderKind.GEMINI, shell=ShellKind.AUTO)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_seed_parent(self) -> str:
        with self.store.create(
            self.cfg,
            title="Root",
            provider="gemini",
            shell="bash -c",
        ) as parent:
            parent.transcript.append_user("Analyze repository architecture")
            parent.transcript.append_assistant("Loaded README.md and mapped core modules.")
            parent.transcript.save(mark_good=True)
            parent.sync_memory_session()
            return parent.session_id

    def test_readonly_sandbox_blocks_workdir_writes_and_allows_scratch(self) -> None:
        from btr.readonly_shell import (
            ReadOnlySandboxUnavailableError,
            ReadOnlyShellExecutor,
            resolve_readonly_sandbox_backend,
        )

        # Fail-closed resolution checks across platforms.
        self.assertEqual(resolve_readonly_sandbox_backend("unsafe-none", platform="win32"), "unsafe-none")
        with self.assertRaises(ReadOnlySandboxUnavailableError):
            resolve_readonly_sandbox_backend("auto", platform="win32", which_fn=lambda _: None)
        with self.assertRaises(ReadOnlySandboxUnavailableError):
            resolve_readonly_sandbox_backend("bwrap", platform="darwin", which_fn=lambda _: "/usr/bin/bwrap")
        with self.assertRaises(ValueError):
            resolve_readonly_sandbox_backend("invalid-mode")

        # Real OS sandbox enforcement check when running on macOS seatbelt or Linux bwrap.
        try:
            backend = resolve_readonly_sandbox_backend("auto")
        except ReadOnlySandboxUnavailableError:
            self.skipTest("no native OS sandbox (seatbelt/bwrap) on this host")

        sess_dir = self.home / "sessions" / "ro-test-sess"
        sess_dir.mkdir(parents=True)
        ro_shell = ReadOnlyShellExecutor(home=self.home, session_dir=sess_dir, sandbox="auto")
        ro_shell.validate()
        self.assertEqual(ro_shell.backend, backend)
        self.assertTrue(ro_shell.is_readonly)

        async def _exercise() -> tuple[Any, Any, Any]:
            base_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "MY_API_KEY": "should-be-scrubbed",
                "NORMAL_VAR": "kept",
            }
            read_res = await ro_shell.run(
                "cat README.md && echo RO=$BTR_READONLY KEY=${MY_API_KEY:-scrubbed} NORM=$NORMAL_VAR",
                cwd=self.workdir,
                timeout_s=15,
                out_file=sess_dir / "log" / "r1.txt",
                env=base_env,
            )
            write_repo_res = await ro_shell.run(
                "touch illegal_write.txt",
                cwd=self.workdir,
                timeout_s=15,
                out_file=sess_dir / "log" / "r2.txt",
                env=base_env,
            )
            write_scratch_res = await ro_shell.run(
                'echo ok > "$BTR_SCRATCH_DIR/scratch.txt" && cat "$BTR_SCRATCH_DIR/scratch.txt"',
                cwd=self.workdir,
                timeout_s=15,
                out_file=sess_dir / "log" / "r3.txt",
                env=base_env,
            )
            return read_res, write_repo_res, write_scratch_res

        read_res, write_repo_res, write_scratch_res = asyncio.run(_exercise())
        self.assertEqual(read_res.exit_code, 0, read_res.shown_output)
        self.assertIn("hello from repo", read_res.shown_output)
        self.assertIn("RO=1 KEY=scrubbed NORM=kept", read_res.shown_output)

        self.assertNotEqual(write_repo_res.exit_code, 0, f"sandbox unexpectedly allowed repo write: {write_repo_res}")
        self.assertFalse((self.workdir / "illegal_write.txt").exists())

        self.assertEqual(write_scratch_res.exit_code, 0, write_scratch_res.shown_output)
        self.assertIn("ok", write_scratch_res.shown_output)

    def test_readonly_fork_preserves_byte_identical_prefix_and_propagates_depth_env(self) -> None:
        from btr.engine import format_session_header
        from btr.fanout import ForkRunSpec, RecursionDepthError, run_fork_headless
        from btr.readonly_shell import ReadOnlyShellExecutor
        from btr.shell import PosixBashExecutor

        parent_id = self._create_seed_parent()
        with self.store.open_readonly(parent_id) as p_sess:
            parent_header = format_session_header(p_sess, PosixBashExecutor())

        captured_headers: list[str] = []
        captured_items: list[list[Any]] = []
        captured_tool_out: list[str] = []

        class _InspectProvider:
            name = "mock-inspect"
            model: str | None = "mock-m"

            def __init__(self) -> None:
                self._step = 0

            def set_model(self, model: str | None) -> None:
                self.model = model

            def mark_synced(self, item_count: int) -> None:
                pass

            async def step(self, items: Any, *, session_header: str, reset: bool = False) -> TurnResult:
                captured_headers.append(session_header)
                captured_items.append(list(items))
                self._step += 1
                if self._step == 1:
                    return TurnResult(
                        text="Checking env vars",
                        tool_calls=[
                            ToolCall(
                                id="c_env",
                                name="shell",
                                command='echo "DEPTH=$BTR_DEPTH MAX=$BTR_MAX_DEPTH PARENT=$BTR_PARENT_SESSION_ID RO=$BTR_READONLY"',
                                description="Inspect branch env",
                            )
                        ],
                        usage=Usage(input_tokens=100, cached_tokens=90, output_tokens=15),
                        model=self.model or "",
                    )
                for it in items:
                    if isinstance(it, ToolResultItem) and it.call_id == "c_env":
                        captured_tool_out.append(it.output)
                return TurnResult(
                    text="Env verified.",
                    tool_calls=[],
                    usage=Usage(input_tokens=120, cached_tokens=100, output_tokens=10),
                    model=self.model or "",
                )

            def cancel(self) -> None:
                pass

            async def close(self) -> None:
                pass

            async def cleanup(self) -> None:
                pass

        # Recursion depth guard must reject depth >= max_depth before creating any fork.
        with self.assertRaises(RecursionDepthError):
            asyncio.run(
                run_fork_headless(
                    self.store,
                    parent_id,
                    ForkRunSpec(prompt="Should be blocked"),
                    current_depth=2,
                    max_depth=2,
                    provider=_InspectProvider(),
                )
            )
        self.assertEqual(len(list((self.home / "sessions").iterdir())), 1)

        # Run a real headless readonly fork (unsafe-none if host lacks seatbelt/bwrap, else native).
        spec = ForkRunSpec(
            prompt="Check env inside readonly fork",
            title="RO Scout",
            readonly=True,
            sandbox="auto" if sys.platform == "darwin" else "unsafe-none",
        )
        res = asyncio.run(
            run_fork_headless(
                self.store,
                parent_id,
                spec,
                current_depth=0,
                max_depth=3,
                provider=_InspectProvider(),
            )
        )
        self.assertEqual(res.status, "done", res.error)
        self.assertTrue(res.cache_shared)
        self.assertTrue(res.readonly)
        self.assertEqual(res.depth, 1)
        self.assertEqual(res.response, "Env verified.")
        self.assertEqual(res.cached_tokens, 190)

        # CRITICAL INVARIANT: top [SESSION CONTEXT] header is 100% byte-identical to parent despite readonly shell!
        self.assertEqual(captured_headers[0], parent_header)
        # Meanwhile, the virtual ForkBoundary projected at index 2 announces the child session + readonly shell!
        boundary_note = captured_items[0][2]
        self.assertIsInstance(boundary_note, HarnessNote)
        self.assertIn(f"session_id: {res.session_id}", boundary_note.content)
        self.assertIn("shell: readonly-", boundary_note.content)
        self.assertIn("sandbox: read-only", boundary_note.content)

        # Env vars propagated per-runtime without touching global os.environ!
        self.assertTrue(captured_tool_out)
        self.assertIn(f"DEPTH=1 MAX=3 PARENT={parent_id} RO=1", captured_tool_out[0])
        self.assertNotIn("BTR_DEPTH", os.environ)
        _ = ReadOnlyShellExecutor  # silence unused import check

    def test_fanout_all_partial_failure_busy_parent_and_auto_merge(self) -> None:
        from btr.fanout import ForkRunSpec, fanout_forks, format_fanout_summary
        from btr.shell import PosixBashExecutor

        parent_id = self._create_seed_parent()

        class _TaggedProvider:
            name = "mock-fanout"

            def __init__(self, model: str | None) -> None:
                self.model = model

            def set_model(self, model: str | None) -> None:
                self.model = model

            def mark_synced(self, item_count: int) -> None:
                pass

            async def step(self, items: Any, *, session_header: str, reset: bool = False) -> TurnResult:
                last_user = next(it.content for it in reversed(items) if isinstance(it, UserItem))
                await asyncio.sleep(0.02)
                if "FAIL" in last_user:
                    raise RuntimeError("synthetic branch boom")
                return TurnResult(
                    text=f"Answer for [{last_user}] via {self.model or 'default'}",
                    tool_calls=[],
                    usage=Usage(input_tokens=50, cached_tokens=40, output_tokens=12),
                    model=self.model or "default",
                )

            def cancel(self) -> None:
                pass

            async def close(self) -> None:
                pass

            async def cleanup(self) -> None:
                pass

        def _pf(*, home: Path, config: Config, shell_name: str) -> Any:
            return _TaggedProvider(config.model)

        specs = [
            ForkRunSpec(prompt="Investigate hypothesis A", title="Hyp A", model="model-a"),
            ForkRunSpec(prompt="Investigate FAIL branch", title="Hyp Fail", model="model-b"),
            ForkRunSpec(prompt="Investigate hypothesis C", title="Hyp C", model="model-c"),
        ]

        # 1. While parent is locked (simulating an active parent agent self-fanning out!), fanout succeeds
        # lock-free and skips auto-merge gracefully instead of losing branch results!
        with self.store.open(parent_id):
            busy_res = asyncio.run(
                fanout_forks(
                    self.store,
                    parent_id,
                    specs,
                    strategy="all",
                    concurrency=2,
                    merge_mode="squash",
                    provider_factory=_pf,
                    shell_factory=lambda _s, _sp: PosixBashExecutor(),
                )
            )
        self.assertEqual([r.status for r in busy_res.results], ["done", "error", "done"])
        self.assertIsNone(busy_res.merge_result)
        self.assertIn("already open", busy_res.merge_skipped_reason.lower())

        # 2. When parent is idle, fanout auto-merges ONLY the 2 succeeded branches via merge_many!
        idle_res = asyncio.run(
            fanout_forks(
                self.store,
                parent_id,
                specs,
                strategy="all",
                concurrency=2,
                merge_mode="pruned",
                merge_summary="Fan-out synthesis",
                provider_factory=_pf,
                shell_factory=lambda _s, _sp: PosixBashExecutor(),
            )
        )
        self.assertEqual([r.status for r in idle_res.results], ["done", "error", "done"])
        self.assertIsInstance(idle_res.merge_result, session_ops.MultiMergeResult)
        assert isinstance(idle_res.merge_result, session_ops.MultiMergeResult)
        self.assertEqual(len(idle_res.merge_result.merged), 2)
        summary_txt = format_fanout_summary(idle_res)
        self.assertIn("2/3 succeeded", summary_txt)
        self.assertIn("Auto-merged 2 branch(es)", summary_txt)

    def test_fanout_speculative_race_cancels_siblings_and_releases_locks(self) -> None:
        from btr.fanout import ForkRunSpec, fanout_forks
        from btr.shell import PosixBashExecutor

        parent_id = self._create_seed_parent()
        cancelled_flags: list[str] = []

        class _RaceProvider:
            name = "mock-race"

            def __init__(self, model: str | None) -> None:
                self.model = model

            def set_model(self, model: str | None) -> None:
                self.model = model

            def mark_synced(self, item_count: int) -> None:
                pass

            async def step(self, items: Any, *, session_header: str, reset: bool = False) -> TurnResult:
                last_user = next(it.content for it in reversed(items) if isinstance(it, UserItem))
                if "FAST_FAIL" in last_user:
                    await asyncio.sleep(0.01)
                    raise RuntimeError("fast failure should NOT stop the race")
                if "WINNER" in last_user:
                    await asyncio.sleep(0.06)
                    return TurnResult(
                        text="Winning solution from branch #2!",
                        tool_calls=[],
                        usage=Usage(input_tokens=60, cached_tokens=50, output_tokens=20),
                        model="fast-model",
                    )
                try:
                    await asyncio.sleep(10.0)
                except asyncio.CancelledError:
                    cancelled_flags.append(last_user)
                    raise
                return TurnResult(text="too late", tool_calls=[], usage=Usage())

            def cancel(self) -> None:
                pass

            async def close(self) -> None:
                pass

            async def cleanup(self) -> None:
                pass

        specs = [
            ForkRunSpec(prompt="FAST_FAIL hypothesis", title="FailFast"),
            ForkRunSpec(prompt="WINNER hypothesis", title="FastWinner"),
            ForkRunSpec(prompt="SLOW_LOSER hypothesis", title="SlowLoser"),
        ]
        race_res = asyncio.run(
            fanout_forks(
                self.store,
                parent_id,
                specs,
                strategy="race",
                concurrency=3,
                merge_mode="squash",
                provider_factory=lambda *, home, config, shell_name: _RaceProvider(config.model),
                shell_factory=lambda _s, _sp: PosixBashExecutor(),
            )
        )
        self.assertLess(race_res.duration_s, 3.0)
        self.assertEqual(race_res.results[0].status, "error")
        self.assertEqual(race_res.results[1].status, "done")
        self.assertEqual(race_res.results[2].status, "cancelled")
        self.assertEqual(race_res.winner_session_id, race_res.results[1].session_id)
        self.assertTrue(cancelled_flags, "slow sibling provider should have received cancellation")

        # Only the winner was merged into parent!
        self.assertIsInstance(race_res.merge_result, session_ops.MergeResult)
        assert isinstance(race_res.merge_result, session_ops.MergeResult)
        self.assertEqual(race_res.merge_result.branch_session_id, race_res.winner_session_id)

        # Cancelled sibling's session lock must be cleanly released (zero lock leaks!).
        slow_sid = race_res.results[2].session_id
        if slow_sid:
            with self.store.open(slow_sid) as reopened:
                self.assertEqual(reopened.session_id, slow_sid)

    def test_cli_fork_run_and_fanout_end_to_end(self) -> None:
        import io
        from unittest import mock

        from btr.cli import main as btr_main
        from btr.fanout import FanoutResult, ForkRunResult

        parent_id = self._create_seed_parent()

        # 1. Test `btr fork --run "..." --merge --json` CLI wiring.
        fake_child_res = ForkRunResult(
            index=0,
            session_id="20261223-200000-fake01",
            parent_id=parent_id,
            title="CLI Run",
            prompt="Check auth",
            status="done",
            response="Auth looks clean.",
            turns=1,
            tool_calls=0,
            input_tokens=40,
            cached_tokens=35,
            output_tokens=10,
            duration_s=0.1,
            cache_shared=True,
            readonly=True,
            depth=1,
            model="test-model",
            provider="mock",
        )

        async def _fake_run_fork(store: SessionStore, pid: str, spec: Any, **kwargs: Any) -> ForkRunResult:
            self.assertEqual(pid, parent_id)
            self.assertEqual(spec.prompt, "Check auth")
            self.assertTrue(spec.readonly)
            self.assertEqual(spec.model, "test-model")
            return fake_child_res

        out = io.StringIO()
        err = io.StringIO()
        with (
            mock.patch("btr.branch_cli.run_fork_headless", side_effect=_fake_run_fork),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = btr_main(
                [
                    "--home",
                    str(self.home),
                    "fork",
                    parent_id,
                    "--run",
                    "Check auth",
                    "--readonly",
                    "--model",
                    "test-model",
                    "--json",
                    "--quiet",
                ]
            )
        self.assertEqual(rc, 0, err.getvalue())
        fork_payload = json.loads(out.getvalue())
        self.assertEqual(fork_payload["session_id"], fake_child_res.session_id)
        self.assertEqual(fork_payload["response"], "Auth looks clean.")
        self.assertTrue(fork_payload["readonly"])

        # 2. Test `btr fanout` with `--models m1,m2 --race --prompts-file --json` spec parsing + dispatch.
        prompts_file = self.root / "prompts.json"
        prompts_file.write_text(
            json.dumps([{"prompt": "Solve bug", "title": "Spec A"}]),
            encoding="utf-8",
        )
        captured_specs: list[Any] = []
        captured_strategy: list[str] = []

        async def _fake_fanout(store: SessionStore, pid: str, specs: Any, **kwargs: Any) -> FanoutResult:
            captured_specs.extend(specs)
            captured_strategy.append(kwargs["strategy"])
            return FanoutResult(
                parent_id=pid,
                strategy=kwargs["strategy"],
                winner_session_id="20261223-200001-win001",
                duration_s=0.2,
                results=(
                    ForkRunResult(
                        index=0,
                        session_id="20261223-200001-win001",
                        parent_id=pid,
                        title=specs[0].title or "b1",
                        prompt=specs[0].prompt,
                        status="done",
                        response="Winner from m1",
                        model=specs[0].model or "",
                        cache_shared=True,
                    ),
                    ForkRunResult(
                        index=1,
                        session_id="20261223-200001-los002",
                        parent_id=pid,
                        title=specs[1].title or "b2",
                        prompt=specs[1].prompt,
                        status="cancelled",
                        model=specs[1].model or "",
                        cache_shared=True,
                    ),
                ),
            )

        out2 = io.StringIO()
        err2 = io.StringIO()
        with (
            mock.patch("btr.branch_cli.fanout_forks", side_effect=_fake_fanout),
            contextlib.redirect_stdout(out2),
            contextlib.redirect_stderr(err2),
        ):
            rc2 = btr_main(
                [
                    "--home",
                    str(self.home),
                    "fanout",
                    parent_id,
                    "--prompts-file",
                    str(prompts_file),
                    "--models",
                    "m1,m2",
                    "--race",
                    "--readonly",
                    "--json",
                    "--quiet",
                ]
            )
        self.assertEqual(rc2, 0, err2.getvalue())
        self.assertEqual(captured_strategy, ["race"])
        self.assertEqual([s.model for s in captured_specs], ["m1", "m2"])
        self.assertTrue(all(s.readonly for s in captured_specs))
        fanout_payload = json.loads(out2.getvalue())
        self.assertEqual(fanout_payload["strategy"], "race")
        self.assertEqual(fanout_payload["winner_session_id"], "20261223-200001-win001")
        self.assertEqual(len(fanout_payload["results"]), 2)

    def _init_git_repo(self, repo_dir: Path) -> str:
        import subprocess

        repo_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo_dir, check=True)
        subprocess.run(["git", "config", "user.email", "btr-test@example.com"], cwd=repo_dir, check=True)
        subprocess.run(["git", "config", "user.name", "BTR Test"], cwd=repo_dir, check=True)
        (repo_dir / "packages" / "app").mkdir(parents=True, exist_ok=True)
        (repo_dir / "shared.txt").write_text("base-line-1\nbase-line-2\n", encoding="utf-8")
        (repo_dir / "packages" / "app" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "initial commit"], cwd=repo_dir, check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()

    def test_wave5_worktree_fork_preserves_cache_and_subdir_and_copy_dirty(self) -> None:
        """Wave 5: `--worktree` creates isolated git worktree preserving subdir, optional `--copy-dirty`, nested root, and 100% KV prefix."""
        import subprocess

        from btr.memory import format_session_tree
        from btr.worktree import NotAGitRepoError

        repo = self.root / "git_repo_w5"
        base_sha = self._init_git_repo(repo)
        sub_wd = repo / "packages" / "app"

        # Non-git directory fails cleanly without leaking a session
        non_git = self.root / "not_a_repo"
        non_git.mkdir(parents=True, exist_ok=True)
        before_sessions = set(self.store.sessions_dir.iterdir()) if self.store.sessions_dir.exists() else set()
        with self.store.create(Config(workdir=str(non_git)), title="NonGit") as ng_sess:
            ng_id = ng_sess.session_id
            with self.assertRaises(NotAGitRepoError):
                session_ops.fork(self.store, ng_sess, title="FailWT", worktree=True)
        after_sessions = set(self.store.sessions_dir.iterdir())
        self.assertEqual({p.name for p in after_sessions - before_sessions}, {ng_id})

        # Create dirty tracked edit + untracked file in parent repo
        (repo / "shared.txt").write_text("base-line-1\nparent-dirty-edit\n", encoding="utf-8")
        (repo / "wip_notes.txt").write_text("untracked parent wip\n", encoding="utf-8")
        parent_status_before = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)

        shell = PosixBashExecutor()
        with self.store.create(Config(workdir=str(sub_wd)), title="MainRepo") as parent:
            parent_id = parent.session_id
            parent.transcript.append_user("Investigate packages/app/mod.py")
            parent.transcript.append_assistant("Read mod.py; VALUE = 1.")
            parent.transcript.save(mark_good=True)

            parent_header = format_session_header(parent, shell)

            # 1) Clean worktree fork (copy_dirty=False)
            with session_ops.fork(
                self.store,
                parent,
                title="Clean Strategy",
                worktree=True,
                worktree_branch="btr/custom-clean",
            ) as clean_child:
                clean_id = clean_child.session_id
                wt_path = Path(clean_child.meta.worktree_path)
                self.assertTrue(wt_path.is_dir())
                self.assertEqual(clean_child.workdir, (wt_path / "packages" / "app").resolve())
                self.assertEqual(clean_child.meta.git_branch, "btr/custom-clean")
                self.assertEqual(clean_child.meta.git_base_commit, base_sha)
                self.assertEqual(Path(clean_child.meta.worktree_repo_root).resolve(), repo.resolve())
                # Clean fork does NOT receive parent dirty edits
                self.assertEqual((wt_path / "shared.txt").read_text(encoding="utf-8"), "base-line-1\nbase-line-2\n")
                self.assertFalse((wt_path / "wip_notes.txt").exists())

                # 100% byte-identical prompt prefix cache proof!
                child_header = format_session_header(clean_child, shell)
                self.assertEqual(child_header, parent_header)
                projected = project_provider_items(clean_child, shell, clean_child.transcript.items)
                self.assertEqual(len(projected), len(parent.transcript.items) + 1)
                self.assertEqual(projected[: len(parent.transcript.items)], list(parent.transcript.items))
                boundary_note = projected[-1]
                self.assertIsInstance(boundary_note, HarnessNote)
                assert isinstance(boundary_note, HarnessNote)
                self.assertIn("git_worktree: branch btr/custom-clean", boundary_note.content)
                self.assertIn(str(clean_child.workdir), boundary_note.content)

                # Nested grandchild worktree still points to TRUE main repo root!
                with session_ops.fork(self.store, clean_child, title="Grandchild WT", worktree=True) as gc:
                    self.assertEqual(Path(gc.meta.worktree_repo_root).resolve(), repo.resolve())
                    self.assertEqual(gc.meta.cache_origin_session_id, parent_id)
                    self.assertEqual(format_session_header(gc, shell), parent_header)

            # 2) `--copy-dirty` worktree fork carries both tracked dirty edit and untracked file
            with session_ops.fork(
                self.store,
                parent,
                title="Dirty Strategy",
                worktree=True,
                copy_dirty=True,
            ) as dirty_child:
                dirty_wt = Path(dirty_child.meta.worktree_path)
                self.assertEqual(
                    (dirty_wt / "shared.txt").read_text(encoding="utf-8"),
                    "base-line-1\nparent-dirty-edit\n",
                )
                self.assertEqual(
                    (dirty_wt / "wip_notes.txt").read_text(encoding="utf-8"),
                    "untracked parent wip\n",
                )

            # Parent git status stayed completely untouched
            parent_status_after = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
            self.assertEqual(parent_status_after, parent_status_before)

            # Tree view automatically displays `[fork@N, cache, wt:btr/custom-clean]`
            assert parent.store is not None
            tree = parent.store.session_tree(parent_id)
            rendered_tree = format_session_tree(tree, current_session_id=parent_id, sanitize=False)
            self.assertIn("wt:btr/custom-clean", rendered_tree)
            self.assertIn(clean_id, rendered_tree)

    def test_wave5_unified_diff_git_apply_git_merge_conflict_abort_and_cleanup(self) -> None:
        """Wave 5: Unified diff_branch (git + context), atomic --git-apply / --git-merge, conflict abort, and cleanup."""
        import subprocess

        from btr.commands import format_branch_diff, format_merge_message
        from btr.worktree import GitConflictError

        repo = self.root / "git_repo_merge"
        self._init_git_repo(repo)

        with self.store.create(Config(workdir=str(repo)), title="ParentGit") as parent:
            parent.transcript.append_user("Refactor shared.txt")
            parent.transcript.append_assistant("Ready to branch.")
            parent.transcript.save(mark_good=True)

            # Branch 1: committed edit + uncommitted edit + untracked file -> test diff & --git-apply
            with session_ops.fork(self.store, parent, title="ApplyBranch", worktree=True) as br1:
                wt1 = Path(br1.meta.worktree_path)
                (wt1 / "shared.txt").write_text("base-line-1\ncommitted-change\n", encoding="utf-8")
                subprocess.run(["git", "add", "shared.txt"], cwd=wt1, check=True)
                subprocess.run(["git", "commit", "-q", "-m", "feat: update shared.txt"], cwd=wt1, check=True)
                (wt1 / "shared.txt").write_text("base-line-1\ncommitted-change\ndirty-extra\n", encoding="utf-8")
                (wt1 / "added_helper.py").write_text("def ok() -> bool:\n    return True\n", encoding="utf-8")
                br1.transcript.append_user("Apply changes")
                br1.transcript.append_assistant("Updated shared.txt and added added_helper.py.")
                br1.transcript.save(mark_good=True)

                diff1 = session_ops.diff_branch(parent, br1)
                self.assertIsNotNone(diff1.git_diff)
                assert diff1.git_diff is not None
                self.assertEqual(diff1.git_diff.commits_ahead, 1)
                self.assertEqual(diff1.git_diff.dirty_files, 2)
                self.assertIn("shared.txt", diff1.git_diff.files_changed)
                self.assertIn("added_helper.py", diff1.git_diff.files_changed)
                self.assertGreater(diff1.git_diff.insertions, 0)
                diff_txt = format_branch_diff(diff1, sanitize=False)
                self.assertIn("Git worktree:", diff_txt)
                self.assertIn("+1 commit(s), 2 dirty file(s)", diff_txt)

                # Dry-run apply mutates neither repo nor transcript
                before_len = len(parent.transcript.items)
                dry_res = session_ops.merge(parent, br1, mode="squash", git_action="apply", dry_run=True)
                self.assertIsNotNone(dry_res.git_result)
                assert dry_res.git_result is not None
                self.assertTrue(dry_res.git_result.dry_run)
                self.assertEqual(len(parent.transcript.items), before_len)
                self.assertFalse((repo / "added_helper.py").exists())

                # Real apply copies committed + dirty + untracked into parent repo
                apply_res = session_ops.merge(parent, br1, mode="squash", git_action="apply")
                self.assertIsNotNone(apply_res.git_result)
                self.assertEqual(
                    (repo / "shared.txt").read_text(encoding="utf-8"),
                    "base-line-1\ncommitted-change\ndirty-extra\n",
                )
                self.assertTrue((repo / "added_helper.py").is_file())
                self.assertIn("Git worktree: branch", parent.transcript.items[-1].to_dict()["content"])
                self.assertIn("Git: Applied patch", format_merge_message(apply_res))

            # Reset parent working tree to clean HEAD for --git-merge test
            subprocess.run(["git", "checkout", "--", "shared.txt"], cwd=repo, check=True)
            (repo / "added_helper.py").unlink()

            # Branch 2: clean committed branch -> --git-merge + --cleanup-worktree + --delete-branch
            with session_ops.fork(
                self.store, parent, title="MergeBranch", worktree=True, worktree_branch="btr/clean-merge"
            ) as br2:
                wt2 = Path(br2.meta.worktree_path)
                (wt2 / "packages" / "app" / "mod.py").write_text("VALUE = 42\n", encoding="utf-8")
                subprocess.run(["git", "add", "."], cwd=wt2, check=True)
                subprocess.run(["git", "commit", "-q", "-m", "feat: set VALUE=42"], cwd=wt2, check=True)
                br2.transcript.append_user("Set VALUE=42")
                br2.transcript.append_assistant("Done and committed.")
                br2.transcript.save(mark_good=True)

                dry_m = session_ops.merge(parent, br2, mode="squash", git_action="merge", dry_run=True)
                self.assertIsNotNone(dry_m.git_result)
                assert dry_m.git_result is not None
                self.assertEqual(dry_m.git_result.commits_merged, 1)

                real_m = session_ops.merge(
                    parent,
                    br2,
                    mode="squash",
                    git_action="merge",
                    cleanup_worktree=True,
                    delete_branch=True,
                )
                self.assertEqual((repo / "packages" / "app" / "mod.py").read_text(encoding="utf-8"), "VALUE = 42\n")
                self.assertFalse(wt2.exists())
                self.assertIsNotNone(real_m.worktree_cleanup)
                assert real_m.worktree_cleanup is not None
                self.assertTrue(real_m.worktree_cleanup.removed_worktree)
                self.assertTrue(real_m.worktree_cleanup.deleted_branch)
                br_check = subprocess.run(
                    ["git", "show-ref", "--verify", "--quiet", "refs/heads/btr/clean-merge"],
                    cwd=repo,
                    check=False,
                )
                self.assertNotEqual(br_check.returncode, 0)

            # Branch 3: conflicting edit -> GitConflictError aborts merge cleanly & leaves parent transcript untouched
            with session_ops.fork(self.store, parent, title="ConflictBranch", worktree=True) as br3:
                wt3 = Path(br3.meta.worktree_path)
                (wt3 / "shared.txt").write_text("branch-3-conflict-line\nbase-line-2\n", encoding="utf-8")
                subprocess.run(["git", "add", "shared.txt"], cwd=wt3, check=True)
                subprocess.run(["git", "commit", "-q", "-m", "branch3 edit"], cwd=wt3, check=True)
                br3.transcript.append_user("Edit shared.txt")
                br3.transcript.append_assistant("Committed branch3 edit.")
                br3.transcript.save(mark_good=True)

                # Make conflicting commit on main repo
                (repo / "shared.txt").write_text("main-conflict-line\nbase-line-2\n", encoding="utf-8")
                subprocess.run(["git", "add", "shared.txt"], cwd=repo, check=True)
                subprocess.run(["git", "commit", "-q", "-m", "main edit"], cwd=repo, check=True)

                before_items = len(parent.transcript.items)
                before_cursors = len(parent.meta.merged_branches)
                with self.assertRaises(GitConflictError) as ctx:
                    session_ops.merge(parent, br3, mode="squash", git_action="merge")
                self.assertIn("shared.txt", ctx.exception.conflicts)
                # Repo is completely clean (git merge --abort ran) and transcript untouched!
                self.assertEqual(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True), "")
                self.assertEqual(len(parent.transcript.items), before_items)
                self.assertEqual(len(parent.meta.merged_branches), before_cursors)

    def test_wave5_parallel_fanout_worktree_isolation_and_cli_worktree_lifecycle(self) -> None:
        """Wave 5: Concurrent `fanout_forks(worktree=True)` isolates edits & commits; CLI `btr fork/diff/worktree` & `/fork --worktree`."""
        from btr.cli import main as btr_main
        from btr.commands import dispatch_slash_command
        from btr.fanout import ForkRunSpec, fanout_forks, format_fanout_summary
        from btr.runtime import SessionRuntime
        repo = self.root / "git_repo_fanout"
        self._init_git_repo(repo)

        with self.store.create(Config(workdir=str(repo)), title="FanoutGitParent") as parent:
            parent_id = parent.session_id
            parent.transcript.append_user("Try two competing implementations in shared.txt")
            parent.transcript.append_assistant("Ready to fan out.")
            parent.transcript.save(mark_good=True)

        class _CodingToolProvider(Provider):
            name = "mock-wt"

            def __init__(self, tag: str) -> None:
                super().__init__()
                self._tag = tag
                self._step = 0

            async def step(self, items: Any, *, session_header: str, reset: bool = False) -> TurnResult:
                self._step += 1
                if self._step == 1:
                    cmd = (
                        f"printf '{self._tag}\n' > shared.txt && "
                        f"git add shared.txt && git commit -q -m 'feat: {self._tag}'"
                    )
                    return TurnResult(
                        text=f"Implementing {self._tag}",
                        tool_calls=[ToolCall(id=f"c_{self._tag}", name="shell", command=cmd, description=f"write {self._tag}")],
                        usage=Usage(input_tokens=400, cached_tokens=360, output_tokens=40),
                    )
                return TurnResult(
                    text=f"Completed {self._tag} cleanly.",
                    tool_calls=[],
                    usage=Usage(input_tokens=450, cached_tokens=400, output_tokens=30),
                )

            def mark_synced(self, item_count: int) -> None:
                pass

            def invalidate(self) -> None:
                pass

            async def close(self) -> None:
                pass

            async def cleanup(self) -> None:
                pass

        counter = {"n": 0}

        def _prov_factory(*, home: Path, config: Config, shell_name: str) -> Provider:
            counter["n"] += 1
            return _CodingToolProvider(f"approach-{counter['n']}")

        specs = [
            ForkRunSpec(prompt="Build approach 1", title="Approach 1", worktree=True),
            ForkRunSpec(prompt="Build approach 2", title="Approach 2", worktree=True),
        ]
        fan_res = asyncio.run(
            fanout_forks(
                self.store,
                parent_id,
                specs,
                strategy="all",
                concurrency=2,
                merge_mode="squash",
                provider_factory=_prov_factory,
            )
        )
        self.assertEqual(len(fan_res.results), 2)
        self.assertTrue(all(r.status == "done" for r in fan_res.results), [(r.status, r.error) for r in fan_res.results])
        self.assertTrue(all(r.cache_shared for r in fan_res.results))
        self.assertNotEqual(fan_res.results[0].worktree_path, fan_res.results[1].worktree_path)
        self.assertNotEqual(fan_res.results[0].git_branch, fan_res.results[1].git_branch)
        self.assertTrue(all(r.git_commits == 1 and r.git_files_changed == 1 for r in fan_res.results))

        # Main parent repo stayed 100% untouched while both worktrees diverged cleanly!
        self.assertEqual((repo / "shared.txt").read_text(encoding="utf-8"), "base-line-1\nbase-line-2\n")
        contents = {
            (Path(r.worktree_path) / "shared.txt").read_text(encoding="utf-8").strip()
            for r in fan_res.results
        }
        self.assertEqual(contents, {"approach-1", "approach-2"})

        summary_txt = format_fanout_summary(fan_res)
        self.assertIn("wt:", summary_txt)
        self.assertIn("(1c/1f)", summary_txt)

        # CLI: `btr diff <branch> --patch` emits real unified diff
        br0_id = fan_res.results[0].session_id
        out_patch = io.StringIO()
        err_patch = io.StringIO()
        with contextlib.redirect_stdout(out_patch), contextlib.redirect_stderr(err_patch):
            rc_p = btr_main(["--home", str(self.home), "diff", br0_id, "--patch"])
        self.assertEqual(rc_p, 0, err_patch.getvalue())
        self.assertIn("diff --git a/shared.txt b/shared.txt", out_patch.getvalue())

        # CLI: `btr fork --worktree --json` creates an unmerged worktree branch
        out_fk = io.StringIO()
        err_fk = io.StringIO()
        with contextlib.redirect_stdout(out_fk), contextlib.redirect_stderr(err_fk):
            rc_fk = btr_main(["--home", str(self.home), "fork", parent_id, "--worktree", "--title", "UnmergedWT", "--json"])
        self.assertEqual(rc_fk, 0, err_fk.getvalue())
        fk_data = json.loads(out_fk.getvalue())
        unmerged_id = fk_data["session_id"]
        self.assertTrue(Path(fk_data["worktree_path"]).is_dir())
        self.assertTrue(fk_data["cache_shared"])

        # CLI: `btr worktree list --json` sees all 3 worktrees (2 merged, 1 unmerged)
        out_ls = io.StringIO()
        with contextlib.redirect_stdout(out_ls):
            rc_ls = btr_main(["--home", str(self.home), "worktree", "list", "--json"])
        self.assertEqual(rc_ls, 0)
        wt_list = json.loads(out_ls.getvalue())
        self.assertEqual(len(wt_list), 3)

        # Dirty one of the merged worktrees so `prune` skips it!
        dirty_merged_id = fan_res.results[1].session_id
        (Path(fan_res.results[1].worktree_path) / "unsaved.txt").write_text("keep me\n", encoding="utf-8")

        # CLI: `btr worktree prune --dry-run --json` -> would prune ONLY br0_id (merged & clean)
        out_pr_dry = io.StringIO()
        with contextlib.redirect_stdout(out_pr_dry):
            rc_prd = btr_main(["--home", str(self.home), "worktree", "prune", "--dry-run", "--json"])
        self.assertEqual(rc_prd, 0)
        prd = json.loads(out_pr_dry.getvalue())
        self.assertEqual([x["session_id"] for x in prd["pruned"]], [br0_id])
        self.assertEqual({x["session_id"] for x in prd["skipped"]}, {dirty_merged_id, unmerged_id})

        # CLI: real `btr worktree prune --json` removes ONLY br0_id's worktree
        out_pr = io.StringIO()
        with contextlib.redirect_stdout(out_pr):
            rc_pr = btr_main(["--home", str(self.home), "worktree", "prune", "--json"])
        self.assertEqual(rc_pr, 0)
        self.assertFalse(Path(fan_res.results[0].worktree_path).exists())
        self.assertTrue(Path(fan_res.results[1].worktree_path).exists())
        self.assertTrue(Path(fk_data["worktree_path"]).exists())

        # CLI: `btr worktree remove <unmerged_id> --force --delete-branch --json`
        out_rm = io.StringIO()
        with contextlib.redirect_stdout(out_rm):
            rc_rm = btr_main(
                ["--home", str(self.home), "worktree", "remove", unmerged_id, "--force", "--delete-branch", "--json"]
            )
        self.assertEqual(rc_rm, 0)
        rm_data = json.loads(out_rm.getvalue())
        self.assertTrue(rm_data["removed_worktree"])
        self.assertTrue(rm_data["deleted_branch"])
        self.assertFalse(Path(fk_data["worktree_path"]).exists())

        # Slash command `/fork --worktree -b btr/slash-wt SlashWT` + `/context`
        rt = SessionRuntime.open(
            store=self.store,
            session_id=parent_id,
            provider_factory=_prov_factory,
        )
        try:
            res_slash = dispatch_slash_command("/fork", "--worktree -b btr/slash-wt SlashWT", rt, sanitize=False)
            self.assertFalse(res_slash.is_error, res_slash.message)
            self.assertIsNotNone(res_slash.new_runtime)
            assert res_slash.new_runtime is not None
            try:
                self.assertIn("btr/slash-wt", res_slash.message)
                ctx_res = dispatch_slash_command("/context", "", res_slash.new_runtime, sanitize=False)
                self.assertIn("git_branch: btr/slash-wt", ctx_res.message)
                self.assertIn("worktree:", ctx_res.message)
            finally:
                asyncio.run(res_slash.new_runtime.aclose())
        finally:
            asyncio.run(rt.aclose())

if __name__ == "__main__":
    unittest.main()


class TestWave6HardeningVerifyAndFuzzer(unittest.TestCase):
    """Wave 6: End-to-end readonly KV-cache fix, Seatbelt sandbox CLI, verified race, and DAG fuzzer."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home = self.root / "btr_home"
        self.workdir = self.root / "repo"
        self.workdir.mkdir()
        self.store = SessionStore(self.home)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _init_git_repo(self, repo: Path) -> None:
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "lab@example.com"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "BTR Lab"], cwd=repo, check=True)
        (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (repo / "test_calc.py").write_text(
            "from calc import add\nassert add(2, 3) == 5, f'got {add(2, 3)}'\nprint('OK')\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "initial buggy calc"], cwd=repo, check=True)

    def test_wave6_readonly_fork_end_to_end_runtime_provider_cache_bytes(self) -> None:
        """Wave 6 Bug Fix #1: Real SessionRuntime.from_session + ReadOnlyShellExecutor keeps 100% byte-identical system prompt, tools, and prefix."""
        from btr.engine import format_session_header, project_provider_items, provider_shell_name_for_session
        from btr.models import ModelSpec
        from btr.providers.gemini import build_gemini_request_body
        from btr.providers.openai_compat import build_openai_request_body
        from btr.readonly_shell import ReadOnlyShellExecutor
        from btr.runtime import SessionRuntime
        from btr.shell import PosixBashExecutor

        captured_shells: list[str] = []

        class _ShellCapturingProvider(Provider):
            name = "capture"

            def __init__(self, shell_name: str) -> None:
                super().__init__()
                self.shell_name = shell_name
                captured_shells.append(shell_name)

            async def step(self, items: Any, *, session_header: str, reset: bool = False) -> TurnResult:
                return TurnResult(text="ok", tool_calls=[], usage=Usage())

            def mark_synced(self, item_count: int) -> None:
                pass

            def invalidate(self) -> None:
                pass

            async def close(self) -> None:
                pass

            async def cleanup(self) -> None:
                pass

        def _cap_factory(*, home: Path, config: Config, shell_name: str) -> Provider:
            return _ShellCapturingProvider(shell_name)

        parent_shell = PosixBashExecutor()
        with self.store.create(
            Config(workdir=str(self.workdir)),
            title="ParentROCache",
            provider="openai",
            shell=parent_shell.shell_name,
        ) as parent:
            parent.transcript.append_user("Analyze module architecture")
            parent.transcript.append_assistant(
                "Inspecting files.",
                tool_calls=(ToolCall(id="c_p1", name="shell", command="ls -la", description="list files"),),
            )
            parent.transcript.append_tool_result("c_p1", command="ls -la", exit_code=0, output="calc.py\ntest_calc.py\n" + "x" * 2000)
            parent.transcript.append_assistant("Architecture mapped.")
            parent.transcript.save(mark_good=True)

            parent_header = format_session_header(parent, parent_shell)
            parent_items = project_provider_items(parent, parent_shell, parent.transcript.items)
            spec = ModelSpec(id="gpt-5-mini", provider="openai", api="openai-completions", base_url="https://api.example.com")
            parent_openai = build_openai_request_body(
                parent_items,
                spec=spec,
                session_header=parent_header,
                shell_name=parent_shell.shell_name,
            )
            parent_gemini = build_gemini_request_body(
                parent_items,
                session_header=parent_header,
                shell_name=parent_shell.shell_name,
            )

            ro_fork = session_ops.fork(self.store, parent, title="ROScout", preserve_cache=True)
            fresh_fork = session_ops.fork(self.store, parent, title="FreshRO", preserve_cache=False)

        # Build a real ReadOnlyShellExecutor (or platform-agnostic readonly shell stub if sandbox binary unavailable)
        class _ReadOnlyStubShell(PosixBashExecutor):
            is_readonly = True

            def __init__(self) -> None:
                super().__init__()
                self.shell_name = "readonly-seatbelt bash -c"

        ro_shell: Any
        try:
            ro_shell = ReadOnlyShellExecutor(home=self.home, session_dir=ro_fork.session_dir, sandbox="auto")
            ro_shell.validate()
        except Exception:
            ro_shell = _ReadOnlyStubShell()

        # 1. Cache-preserving readonly fork through SessionRuntime.from_session
        rt_ro = SessionRuntime.from_session(
            store=self.store,
            session=ro_fork,
            shell=ro_shell,
            provider_factory=_cap_factory,
            resumed=False,
        )
        try:
            # Provider received parent's origin shell_name, NOT readonly-seatbelt!
            self.assertEqual(captured_shells[-1], parent_shell.shell_name)
            self.assertEqual(provider_shell_name_for_session(ro_fork, ro_shell), parent_shell.shell_name)
            # While session.meta.shell records the real active readonly shell!
            self.assertEqual(ro_fork.meta.shell, ro_shell.shell_name)

            ro_fork.transcript.append_user("Audit security edge cases read-only")
            child_header = format_session_header(ro_fork, ro_shell)
            child_items = project_provider_items(ro_fork, ro_shell, ro_fork.transcript.items)
            child_openai = build_openai_request_body(
                child_items,
                spec=spec,
                session_header=child_header,
                shell_name=captured_shells[-1],
            )
            child_gemini = build_gemini_request_body(
                child_items,
                session_header=child_header,
                shell_name=captured_shells[-1],
            )

            # 100% byte-identical system prompt, tools declaration, cache key, and inherited messages!
            self.assertEqual(child_openai["tools"], parent_openai["tools"])
            self.assertEqual(child_openai["prompt_cache_key"], parent_openai["prompt_cache_key"])
            self.assertEqual(child_openai["messages"][: len(parent_openai["messages"])], parent_openai["messages"])
            self.assertEqual(child_gemini["systemInstruction"], parent_gemini["systemInstruction"])
            self.assertEqual(child_gemini["tools"], parent_gemini["tools"])
            self.assertEqual(child_gemini["contents"][: len(parent_gemini["contents"])], parent_gemini["contents"])

            # Yet the projected virtual ForkBoundary note clearly informs the model of its readonly sandbox!
            boundary_notes = [it for it in child_items if isinstance(it, HarnessNote) and "forked from session" in it.content]
            self.assertEqual(len(boundary_notes), 1)
            self.assertIn(ro_shell.shell_name, boundary_notes[0].content)
            self.assertIn("sandbox: read-only", boundary_notes[0].content)
        finally:
            asyncio.run(rt_ro.aclose())

        # 2. Fresh (--no-cache) readonly fork passes its real readonly shell_name straight to the provider
        rt_fresh = SessionRuntime.from_session(
            store=self.store,
            session=fresh_fork,
            shell=ro_shell,
            provider_factory=_cap_factory,
            resumed=False,
        )
        try:
            self.assertEqual(captured_shells[-1], ro_shell.shell_name)
        finally:
            asyncio.run(rt_fresh.aclose())

    def test_wave6_mem_tree_and_readonly_sandbox_cli_execution(self) -> None:
        """Wave 6 Bug Fix #2 & Feature #3: `mem tree` + zero-write `btr diff|tree|worktree list` inside real Seatbelt sandbox."""
        from btr.memory.cli import main as mem_main
        from btr.readonly_shell import ReadOnlySandboxUnavailableError, ReadOnlyShellExecutor

        repo = self.root / "ro_sandbox_repo"
        self._init_git_repo(repo)

        with self.store.create(Config(workdir=str(repo)), title="SandboxRoot") as root_sess:
            root_id = root_sess.session_id
            root_sess.transcript.append_user("Initial question")
            root_sess.transcript.append_assistant("Initial answer")
            root_sess.transcript.save(mark_good=True)

            with session_ops.fork(self.store, root_sess, title="MergedBranch") as br_a:
                br_a_id = br_a.session_id
                br_a.transcript.append_user("Check edge case A")
                br_a.transcript.append_assistant("Edge case A confirmed.")
                br_a.transcript.save(mark_good=True)
                session_ops.merge(root_sess, br_a, mode="squash")

            with session_ops.fork(self.store, root_sess, title="WorktreeBranch", worktree=True) as br_b:
                br_b_id = br_b.session_id
                br_b.transcript.append_user("Prototype fix in worktree")
                br_b.transcript.append_assistant("Fix drafted.")
                br_b.transcript.save(mark_good=True)
                with session_ops.fork(self.store, br_b, title="GrandchildBranch") as gc:
                    gc_id = gc.session_id
                    gc.transcript.append_user("Sub-analysis")
                    gc.transcript.append_assistant("Sub-analysis done.")
                    gc.transcript.save(mark_good=True)

        # 1. `mem tree` with explicit prefix, JSON, and $BTR_SESSION_ID default focusing
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = mem_main(["--home", str(self.home), "tree", br_b_id[-6:]])
        self.assertEqual(rc, 0, err.getvalue())
        tree_txt = out.getvalue()
        self.assertIn(root_id, tree_txt)
        self.assertIn(br_a_id, tree_txt)
        self.assertIn(br_b_id, tree_txt)
        self.assertIn(gc_id, tree_txt)
        self.assertIn("merged", tree_txt)
        self.assertIn("wt:", tree_txt)

        out_json = io.StringIO()
        old_env_sid = os.environ.get("BTR_SESSION_ID")
        try:
            os.environ["BTR_SESSION_ID"] = gc_id
            with contextlib.redirect_stdout(out_json):
                rc_j = mem_main(["--home", str(self.home), "tree", "--json"])
        finally:
            if old_env_sid is None:
                os.environ.pop("BTR_SESSION_ID", None)
            else:
                os.environ["BTR_SESSION_ID"] = old_env_sid
        self.assertEqual(rc_j, 0)
        parsed = json.loads(out_json.getvalue())
        self.assertEqual(parsed["focus_session_id"], gc_id)
        self.assertIn(root_id, parsed["nodes"])
        self.assertIn(br_b_id, parsed["nodes"])

        # 2. Read-only SessionStore forbids writes and allows open_readonly without touching memory.db
        ro_store = SessionStore(self.home, readonly=True)
        with self.assertRaises(RuntimeError):
            ro_store.create(Config(workdir=str(repo)))
        with self.assertRaises(RuntimeError):
            ro_store.open(root_id)
        with ro_store.open_readonly(br_b_id) as ro_snap:
            self.assertIsNone(ro_snap.store)
            self.assertGreaterEqual(ro_snap.memory_stats()[0], 4)
            self.assertEqual(ro_snap.session_tree()["focus_session_id"], br_b_id)

        # 3. Execute real `btr diff`, `btr tree`, `btr worktree list`, and `mem tree` INSIDE live OS Seatbelt/bwrap sandbox!
        sandbox_sdir = self.home / "sessions" / "sandbox_probe"
        sandbox_sdir.mkdir(parents=True, exist_ok=True)
        try:
            ro_exec = ReadOnlyShellExecutor(home=self.home, session_dir=sandbox_sdir, sandbox="auto")
            ro_exec.validate()
        except ReadOnlySandboxUnavailableError:
            self.skipTest("OS read-only sandbox unavailable on this host")

        py_exe = sys.executable
        env = dict(os.environ)
        env["BTR_HOME"] = str(self.home)
        env["BTR_SESSION_ID"] = gc_id
        for label, cmd in [
            ("mem-tree", f"{py_exe!r} -m btr.memory --home {str(self.home)!r} tree"),
            ("btr-tree", f"{py_exe!r} -m btr --home {str(self.home)!r} tree {br_b_id!r}"),
            ("btr-diff", f"{py_exe!r} -m btr --home {str(self.home)!r} diff {br_b_id!r}"),
            ("btr-wt-list", f"{py_exe!r} -m btr --home {str(self.home)!r} worktree list"),
        ]:
            res = asyncio.run(
                ro_exec.run(
                    cmd,
                    cwd=repo,
                    timeout_s=30,
                    out_file=sandbox_sdir / f"{label}.txt",
                    env=env,
                )
            )
            self.assertEqual(res.exit_code, 0, f"{label} failed inside OS read-only sandbox: {res.shown_output}")

    def test_wave6_verified_speculative_race_worktree_auto_merge_and_loser_cleanup(self) -> None:
        """Wave 6 Feature #4: `--race --worktree --verify` rejects fast failing branch, lets verified branch win, cancels slow sibling, applies git diff, and cleans up losers."""
        from btr.fanout import ForkRunSpec, fanout_forks, format_fanout_summary

        repo = self.root / "verify_race_repo"
        self._init_git_repo(repo)

        with self.store.create(Config(workdir=str(repo)), title="VerifyRaceParent") as parent:
            parent_id = parent.session_id
            parent.transcript.append_user("Fix calc.py so test_calc.py passes")
            parent.transcript.append_assistant("Spawning speculative verified branches.")
            parent.transcript.save(mark_good=True)

        class _RaceCandidateProvider(Provider):
            name = "mock-race"

            def __init__(self) -> None:
                super().__init__()
                self._step = 0

            async def step(self, items: Any, *, session_header: str, reset: bool = False) -> TurnResult:
                self._step += 1
                last_user = next((it.content for it in reversed(items) if isinstance(it, UserItem)), "")
                role = (
                    "fast_bad"
                    if "Attempt 1" in last_user
                    else ("medium_good" if "Attempt 2" in last_user else "slow_sibling")
                )
                if role == "fast_bad":
                    if self._step == 1:
                        await asyncio.sleep(0.02)
                        return TurnResult(
                            text="Trying multiplication",
                            tool_calls=[
                                ToolCall(
                                    id="c_bad",
                                    name="shell",
                                    command="printf 'def add(a, b):\n    return a * b\n' > calc.py",
                                    description="write buggy patch",
                                )
                            ],
                            usage=Usage(input_tokens=300, cached_tokens=270, output_tokens=30),
                        )
                    return TurnResult(
                        text="Fast candidate finished (multiplication).",
                        tool_calls=[],
                        usage=Usage(input_tokens=320, cached_tokens=290, output_tokens=20),
                    )
                if role == "medium_good":
                    if self._step == 1:
                        await asyncio.sleep(0.25)
                        return TurnResult(
                            text="Fixing subtraction to addition",
                            tool_calls=[
                                ToolCall(
                                    id="c_good",
                                    name="shell",
                                    command="printf 'def add(a, b):\n    return a + b\n' > calc.py",
                                    description="write correct fix",
                                )
                            ],
                            usage=Usage(input_tokens=300, cached_tokens=270, output_tokens=30),
                        )
                    return TurnResult(
                        text="Fixed add(a, b) to return a + b.",
                        tool_calls=[],
                        usage=Usage(input_tokens=320, cached_tokens=290, output_tokens=20),
                    )
                # slow sibling — should be cancelled promptly once medium_good passes verification!
                await asyncio.sleep(5.0)
                return TurnResult(text="Too slow.", tool_calls=[], usage=Usage())

            def mark_synced(self, item_count: int) -> None:
                pass

            def invalidate(self) -> None:
                pass

            async def close(self) -> None:
                pass

            async def cleanup(self) -> None:
                pass

        def _factory(*, home: Path, config: Config, shell_name: str) -> Provider:
            return _RaceCandidateProvider()

        verify_cmd = f"{sys.executable!r} test_calc.py"
        specs = [
            ForkRunSpec(prompt="Attempt 1", title="FastBad", worktree=True, verify_cmd=verify_cmd),
            ForkRunSpec(prompt="Attempt 2", title="MediumGood", worktree=True, verify_cmd=verify_cmd),
            ForkRunSpec(prompt="Attempt 3", title="SlowSibling", worktree=True, verify_cmd=verify_cmd),
        ]

        t0 = time.monotonic()
        res = asyncio.run(
            fanout_forks(
                self.store,
                parent_id,
                specs,
                strategy="race",
                concurrency=3,
                merge_mode="squash",
                git_action="apply",
                cleanup_worktree=True,
                cleanup_losers=True,
                force_cleanup=True,
                delete_branch=True,
                provider_factory=_factory,
            )
        )
        elapsed = time.monotonic() - t0

        self.assertLess(elapsed, 3.5, f"slow sibling should have been cancelled quickly, took {elapsed:.2f}s")
        self.assertEqual(res.results[0].status, "verify_failed")
        self.assertIs(res.results[0].verify_passed, False)
        self.assertNotEqual(res.results[0].verify_exit, 0)
        self.assertIn("Fast candidate finished", res.results[0].response)

        self.assertEqual(res.results[1].status, "done")
        self.assertIs(res.results[1].verify_passed, True)
        self.assertEqual(res.results[1].verify_exit, 0)
        self.assertEqual(res.winner_session_id, res.results[1].session_id)

        self.assertEqual(res.results[2].status, "cancelled")

        # Winning code fix was atomically applied into the main parent repo AND passes test_calc.py!
        self.assertIn("return a + b", (repo / "calc.py").read_text(encoding="utf-8"))
        chk = subprocess.run([sys.executable, "test_calc.py"], cwd=repo, capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        # Winning context was squashed into parent session!
        self.assertIsNotNone(res.merge_result)
        with self.store.open_readonly(parent_id) as p_snap:
            merged_notes = [it.content for it in p_snap.transcript.items if isinstance(it, HarnessNote)]
            self.assertTrue(any("Fixed add(a, b) to return a + b" in n for n in merged_notes))

        # Both winner AND loser worktrees were cleaned up (only main repo worktree remains)!
        wt_list = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=repo, capture_output=True, text=True)
        wt_entries = [ln for ln in wt_list.stdout.splitlines() if ln.startswith("worktree ")]
        self.assertEqual(len(wt_entries), 1, f"leaked worktrees: {wt_entries}")
        self.assertGreaterEqual(len(res.cleaned_worktrees), 1)

        summary_txt = format_fanout_summary(res)
        self.assertIn("WINNER", summary_txt)
        self.assertIn("verify=ok", summary_txt)
        self.assertIn("verify=exit", summary_txt)
        self.assertIn("Cleaned up", summary_txt)

        # Also check multi-winner safety guard for auto_merge_branches(git_action="apply")
        from btr.fanout import auto_merge_branches

        mres, reason = auto_merge_branches(
            self.store,
            parent_id,
            [res.results[0].session_id, res.results[1].session_id],
            merge_mode="squash",
            git_action="apply",
        )
        self.assertIsNone(mres)
        self.assertIn("cannot auto-apply git changes from 2 passing branches", reason)

    def test_wave6_property_based_randomized_dag_fuzzer(self) -> None:
        """Wave 6 Feature #5: Randomized property-based state-machine fuzzer verifying 6 structural invariants across 120+ DAG transitions."""
        import random

        from btr.engine import format_session_header, project_provider_items
        from btr.shell import PosixBashExecutor

        shell = PosixBashExecutor()

        def _assert_session_invariants(sess: Session, step_label: str) -> None:
            items = sess.transcript.items
            # 1. Zero open/unpaired tool calls, zero orphan tool results, zero duplicate call_ids!
            self.assertEqual(sess.transcript.open_tool_calls(), [], f"{step_label}: open tool calls in {sess.session_id}")
            seen_item_ids: set[str] = set()
            seen_call_ids: set[str] = set()
            answered_call_ids: set[str] = set()
            pending_calls: set[str] = set()
            for it in items:
                item_id = getattr(it, "id", "")
                if item_id:
                    self.assertNotIn(item_id, seen_item_ids, f"{step_label}: duplicate item id {item_id}")
                    seen_item_ids.add(item_id)
                if isinstance(it, AssistantItem):
                    for tc in it.tool_calls:
                        self.assertNotIn(tc.id, seen_call_ids, f"{step_label}: duplicate call_id {tc.id}")
                        seen_call_ids.add(tc.id)
                        pending_calls.add(tc.id)
                elif isinstance(it, ToolResultItem):
                    self.assertIn(it.call_id, pending_calls, f"{step_label}: orphan/out-of-order tool result {it.call_id}")
                    self.assertNotIn(it.call_id, answered_call_ids, f"{step_label}: duplicate tool result {it.call_id}")
                    pending_calls.remove(it.call_id)
                    answered_call_ids.add(it.call_id)
            self.assertEqual(pending_calls, set(), f"{step_label}: unanswered tool calls {pending_calls}")

            # 2. Disk persistence round-trip matches in-memory transcript
            reloaded = TranscriptManager(sess.session_dir)
            reloaded.load_existing()
            self.assertEqual(len(reloaded.items), len(items), f"{step_label}: disk/memory length mismatch")

            # 3. Prefix-cache projection never splits assistant(tool_calls) -> tool and pins header iff full prefix intact
            from btr.transcript import prefix_digest_of, validate_tool_call_protocol

            hdr = format_session_header(sess, shell)
            proj = project_provider_items(sess, shell, items)
            self.assertGreaterEqual(len(proj), len(items))
            validate_tool_call_protocol(proj)
            if (
                sess.meta.cache_origin_session_id
                and sess.meta.fork_boundaries
                and items
                and all(
                    0 < b.item_index <= len(items)
                    and (not b.prefix_sha or prefix_digest_of(items, b.item_index) == b.prefix_sha)
                    and not (b.item_index < len(items) and isinstance(items[b.item_index], ToolResultItem))
                    for b in sess.meta.fork_boundaries
                )
            ):
                self.assertIn(f"session_id: {sess.meta.cache_origin_session_id}", hdr)

        for seed in (7, 42, 1337, 2026, 9001):
            rng = random.Random(seed)
            fuzz_home = self.root / f"fuzz_home_{seed}"
            fuzz_store = SessionStore(fuzz_home)
            session_ids: list[str] = []
            parent_of: dict[str, str] = {}

            with fuzz_store.create(Config(workdir=str(self.workdir)), title=f"Root-{seed}", shell=shell.shell_name) as root_s:
                root_s.transcript.append_user(f"Seed {seed} kickoff")
                root_s.transcript.append_assistant(f"Kickoff response {seed}")
                root_s.transcript.save(mark_good=True)
                session_ids.append(root_s.session_id)
                _assert_session_invariants(root_s, f"seed={seed}:init")

            for step in range(50):
                op = rng.choices(
                    [
                        "add_turn",
                        "add_tool_turn",
                        "fork",
                        "prune_prefix",
                        "rewind",
                        "merge",
                    ],
                    weights=[22, 20, 18, 8, 8, 24],
                    k=1,
                )[0]
                label = f"seed={seed}:step={step}:op={op}"

                if op == "add_turn":
                    sid = rng.choice(session_ids)
                    with fuzz_store.open(sid) as s:
                        s.transcript.append_user(f"Prompt {seed}-{step}")
                        s.transcript.append_assistant(f"Answer {seed}-{step} from {sid}")
                        s.transcript.save(mark_good=True)
                        _assert_session_invariants(s, label)

                elif op == "add_tool_turn":
                    sid = rng.choice(session_ids)
                    with fuzz_store.open(sid) as s:
                        cid = f"c_{seed}_{step}_{rng.randint(100, 999)}"
                        s.transcript.append_user(f"Run tool {step}")
                        s.transcript.append_assistant(
                            f"Running tool {step}",
                            tool_calls=(ToolCall(id=cid, name="shell", command=f"echo {step}", description="echo"),),
                        )
                        s.transcript.append_tool_result(cid, command=f"echo {step}", exit_code=0, output=f"out-{step} " + "z" * 300)
                        s.transcript.append_assistant(f"Observed out-{step}")
                        s.transcript.save(mark_good=True)
                        _assert_session_invariants(s, label)

                elif op == "fork" and len(session_ids) < 10:
                    pid = rng.choice(session_ids)
                    preserve = rng.choice([True, True, False])
                    with fuzz_store.open_readonly(pid) as p_snap, session_ops.fork(
                        fuzz_store,
                        p_snap,
                        title=f"Fork-{step}",
                        preserve_cache=preserve,
                    ) as child:
                        session_ids.append(child.session_id)
                        parent_of[child.session_id] = pid
                        _assert_session_invariants(child, label)

                elif op == "prune_prefix":
                    sid = rng.choice(session_ids)
                    with fuzz_store.open(sid) as s:
                        # Safely drop the first complete turn if > 4 items exist
                        turns = s.transcript.user_turn_indices()
                        if len(turns) >= 3:
                            cut = turns[1][0]
                            remaining = s.transcript.items[cut:]
                            if remaining and not any(isinstance(x, ToolResultItem) for x in remaining[:1]):
                                s.replace_transcript(remaining, reason=f"fuzz prune prefix {step}")
                        _assert_session_invariants(s, label)

                elif op == "rewind":
                    sid = rng.choice(session_ids)
                    with fuzz_store.open(sid) as s:
                        turns = s.transcript.user_turn_indices()
                        if len(turns) >= 2:
                            target_turn = rng.randint(1, len(turns) - 1)
                            session_ops.rewind(s, target_turn)
                        _assert_session_invariants(s, label)

                elif op == "merge" and len(session_ids) >= 2:
                    # Pick any (target, branch) pair (prefer ancestor/parent targets, also test siblings!)
                    br_id = rng.choice(session_ids[1:])
                    tgt_candidates = [sid for sid in session_ids if sid != br_id]
                    if br_id in parent_of and rng.random() < 0.7:
                        tgt_id = parent_of[br_id]
                    else:
                        tgt_id = rng.choice(tgt_candidates)
                    modes: tuple[session_ops.MergeMode, ...] = ("squash", "pruned", "replay")
                    mode: session_ops.MergeMode = rng.choice(modes)
                    with fuzz_store.open(tgt_id) as tgt, fuzz_store.open_readonly(br_id) as br:
                        diff = session_ops.diff_branch(tgt, br)
                        before_len = len(tgt.transcript.items)
                        if diff.pending_items == 0:
                            with self.assertRaises(ValueError, msg=f"{label}: expected up-to-date ValueError"):
                                session_ops.merge(tgt, br, mode=mode)
                            self.assertEqual(len(tgt.transcript.items), before_len, label)
                        elif mode in ("pruned", "replay") and not diff.replay_valid:
                            with self.assertRaises(ValueError, msg=f"{label}: expected replay validation ValueError"):
                                session_ops.merge(tgt, br, mode=mode)
                            self.assertEqual(len(tgt.transcript.items), before_len, label)
                        else:
                            dry = session_ops.merge(tgt, br, mode=mode, dry_run=True)
                            self.assertTrue(dry.dry_run, label)
                            self.assertEqual(len(tgt.transcript.items), before_len, f"{label}: dry_run mutated target")
                            res = session_ops.merge(tgt, br, mode=mode)
                            self.assertEqual(res.merged_items, dry.merged_items, label)
                            # Immediate second merge MUST be rejected as already merged (cursor idempotency)!
                            with self.assertRaises(ValueError, msg=f"{label}: second merge was not blocked by cursor!"):
                                session_ops.merge(tgt, br, mode=mode)
                        _assert_session_invariants(tgt, label)

            # End-of-seed DAG check: lineage tree must be acyclic and contain every session!
            with fuzz_store.open_readonly(session_ids[0]) as r_snap:
                tree = r_snap.session_tree(limit=100)
                self.assertEqual(len(tree["nodes"]), len(session_ids), f"seed={seed}: missing nodes in lineage tree")
