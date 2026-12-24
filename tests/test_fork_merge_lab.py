"""Experimental Wave 1+ tests for Fork & Merge audit fixes, rich merge modes, and cache preservation."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import tempfile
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
from btr.session import SessionStore
from btr.shell import PosixBashExecutor
from btr.transcript import serialize_items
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
        def fake_fetch(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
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


if __name__ == "__main__":
    unittest.main()
