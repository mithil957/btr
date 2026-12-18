"""Tests for strict transcript schema validation, mid-turn tail merge, safe rollback, and error recovery."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from btr.config import Config
from btr.engine import TurnEngine
from btr.events import HarnessEvent, RunFinishedEvent, TranscriptRollbackEvent
from btr.providers.base import (
    Provider,
    ProviderRequestError,
    ProviderTransientError,
    TurnResult,
    Usage,
    classify_provider_error,
)
from btr.registry import create_shell
from btr.session import SessionStore
from btr.transcript import (
    TranscriptManager,
    TranscriptValidationError,
    parse_transcript,
    serialize_items,
)
from btr.types import (
    AssistantItem,
    CustomItem,
    ToolResultItem,
    TranscriptItem,
    UserItem,
)


class _ScriptedOutcomeProvider(Provider):
    """Test provider that yields either `TurnResult`s or raises scripted `ProviderError`s."""

    name = "mock"

    def __init__(self, outcomes: list[TurnResult | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        self.calls.append({"reset": reset, "items": list(items)})
        nxt = self.outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class TestTranscript(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.session_dir = self.root / "sess1"
        self.tm = TranscriptManager(self.session_dir)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_mid_turn_edit_preserves_in_memory_tail(self) -> None:
        self.tm.append_user("Old long prompt 1")
        self.tm.append_assistant("Old long answer 1")
        self.tm.save()  # saved_len = 2

        # Mid-turn in-memory additions (not yet saved to disk)
        self.tm.append_assistant(
            "Pruning context",
            [{"id": "c1", "name": "shell", "command": "prune", "description": "Prune"}],
        )
        self.tm.append_tool_result("c1", command="prune", exit_code=0, output="pruned")

        # Simulate the model rewriting transcript.json via shell during c1
        self.tm.path.write_text(
            json.dumps({"items": [{"role": "summary", "content": "Short summary of turn 1"}]}),
            encoding="utf-8",
        )

        ev = self.tm.detect_and_load_edit("mid_turn")
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertTrue(ev.ok)
        self.assertEqual(ev.items_before, 2)
        self.assertEqual(ev.items_after, 1)
        self.assertEqual(ev.tail_kept, 2)
        self.assertEqual(len(self.tm.items), 3)
        self.assertIsInstance(self.tm.items[0], CustomItem)
        self.assertEqual(self.tm.items[0].role, "summary")
        self.assertIsInstance(self.tm.items[1], AssistantItem)
        self.assertIsInstance(self.tm.items[2], ToolResultItem)
        self.assertTrue(self.tm.edited_pending)

    def test_invalid_json_edit_stashes_rejected_draft_and_keeps_prior_items(self) -> None:
        self.tm.append_user("hello")
        self.tm.save()
        broken_draft = "{not valid json, trailing comma}"
        self.tm.path.write_text(broken_draft, encoding="utf-8")

        ev = self.tm.detect_and_load_edit("between_turns")
        assert ev is not None
        self.assertFalse(ev.ok)
        self.assertEqual(ev.rejected_path, str(self.tm.rejected_path))
        self.assertEqual(self.tm.rejected_path.read_text(encoding="utf-8"), broken_draft)
        self.assertEqual(len(self.tm.items), 1)
        # Re-checking unchanged corrupt file doesn't spam again
        self.assertIsNone(self.tm.detect_and_load_edit("between_turns"))

        # Subsequent save overwrites transcript.json cleanly while rejected draft stays intact.
        self.tm.save()
        self.assertEqual(self.tm.rejected_path.read_text(encoding="utf-8"), broken_draft)

    def test_strict_schema_validation_rejects_poisoned_shapes(self) -> None:
        bad_payloads = [
            ("{}", "items"),
            ('{"items": "not-a-list"}', "list"),
            ('{"items": [42]}', "JSON object"),
            ('{"items": [{"role": 123, "content": "x"}]}', "role"),
            ('{"items": [{"role": "   ", "content": "x"}]}', "role"),
            ('{"items": [{"role": "user", "content": 99}]}', "content"),
            ('{"items": [{"role": "assistant", "tool_calls": 42}]}', "tool_calls"),
            ('{"items": [{"role": "assistant", "tool_calls": ["bad"]}]}', "tool_calls[0]"),
            ('{"items": [{"role": "assistant", "tool_calls": [{"command": "ls", "timeout_s": true}]}]}', "timeout_s"),
            ('{"items": [{"role": "tool", "call_id": "c1", "exit_code": true}]}', "exit_code"),
            ('{"items": [{"role": "harness"}]}', "content"),
            ('{"items": [{"role": "summary", "n": NaN}]}', "constant"),
        ]
        for raw, expected_hint in bad_payloads:
            with self.assertRaises(TranscriptValidationError, msg=f"should reject {raw}") as cm:
                parse_transcript(raw)
            self.assertIn(expected_hint, str(cm.exception))

        # Custom roles with arbitrary JSON fields remain valid.
        parsed_custom = parse_transcript('{"items": [{"role": "summary", "content": "ok", "meta": [1, 2]}]}')
        self.assertEqual(len(parsed_custom), 1)
        self.assertIsInstance(parsed_custom[0], CustomItem)

        # Poisoned tool_calls: 42 edited mid-turn is rejected, stashed, and never bricks open_tool_calls/serialize.
        self.tm.append_user("start")
        self.tm.save()
        poisoned = json.dumps({"items": [{"role": "assistant", "tool_calls": 42}]})
        self.tm.path.write_text(poisoned, encoding="utf-8")
        ev = self.tm.detect_and_load_edit("mid_turn")
        assert ev is not None
        self.assertFalse(ev.ok)
        self.assertIn("tool_calls", ev.error)
        self.assertEqual(self.tm.rejected_path.read_text(encoding="utf-8"), poisoned)
        self.assertEqual(self.tm.open_tool_calls(), [])
        self.assertIn("start", serialize_items(self.tm.items))

    def test_load_existing_falls_back_to_last_good_on_schema_error(self) -> None:
        self.tm.append_user("good prompt before corruption")
        self.tm.append_assistant("good reply")
        self.tm.save()

        # Poison transcript.json with valid JSON that violates schema (would previously brick resume!).
        poisoned = json.dumps({"items": [{"role": "assistant", "tool_calls": 42}]})
        self.tm.path.write_text(poisoned, encoding="utf-8")

        resumed = TranscriptManager(self.session_dir)
        self.assertTrue(resumed.load_existing())
        self.assertEqual(len(resumed.items), 2)
        self.assertIsInstance(resumed.items[0], UserItem)
        assert isinstance(resumed.items[0], UserItem)
        self.assertEqual(resumed.items[0].content, "good prompt before corruption")
        self.assertEqual(resumed.rejected_path.read_text(encoding="utf-8"), poisoned)
        # Healing must immediately rewrite transcript.json so the next edit check is a no-op.
        healed_payload = json.loads(resumed.path.read_text(encoding="utf-8"))
        self.assertEqual(len(healed_payload["items"]), 2)
        self.assertEqual(healed_payload["items"][0]["content"], "good prompt before corruption")
        self.assertIsNone(resumed.detect_and_load_edit("between_turns"))
        # Resume repair & serialization work cleanly with zero TypeError.
        self.assertEqual(resumed.repair_open_calls("[interrupted]"), 0)
        self.assertIn("good prompt before corruption", serialize_items(resumed.items))

    def test_rollback_to_last_good(self) -> None:
        self.tm.append_user("good turn")
        self.tm.save()
        self.tm.mark_accepted()
        self.tm.path.write_text(json.dumps({"items": [{"role": "user", "content": "bad edit"}]}), encoding="utf-8")
        ev = self.tm.detect_and_load_edit("before_call")
        assert ev is not None and ev.ok
        self.tm.save()  # edited_pending=True, so last_good is NOT overwritten
        self.assertTrue(self.tm.rollback_to_last_good())
        self.assertEqual(len(self.tm.items), 1)
        assert isinstance(self.tm.items[0], UserItem)
        self.assertEqual(self.tm.items[0].content, "good turn")

    def test_between_turns_rollback_preserves_new_user_prompt(self) -> None:
        provider = _ScriptedOutcomeProvider(
            [
                TurnResult(text="Initial reply", tool_calls=[], usage=Usage(input_tokens=100, output_tokens=20)),
                ProviderRequestError("400 Bad Request: context invalid after edit"),
                TurnResult(text="Recovered answer", tool_calls=[], usage=Usage(input_tokens=120, output_tokens=25)),
            ]
        )
        events_seen: list[HarnessEvent] = []
        store = SessionStore(self.root / "home")

        async def _drive() -> tuple[RunFinishedEvent, RunFinishedEvent]:
            with store.create(Config(workdir=str(self.root))) as session:
                engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                r1: RunFinishedEvent | None = None
                async for ev in engine.run_turn("First prompt"):
                    events_seen.append(ev)
                    if isinstance(ev, RunFinishedEvent):
                        r1 = ev

                # Simulate human editing transcript.json between turns.
                session.transcript.path.write_text(
                    json.dumps({"items": [{"role": "summary", "content": "risky edited summary"}]}),
                    encoding="utf-8",
                )

                r2: RunFinishedEvent | None = None
                async for ev in engine.run_turn("IMPORTANT NEW USER PROMPT"):
                    events_seen.append(ev)
                    if isinstance(ev, RunFinishedEvent):
                        r2 = ev
                assert r1 is not None and r2 is not None
                return r1, r2

        r1, r2 = asyncio.run(_drive())
        self.assertEqual((r1.status, r1.response), ("done", "Initial reply"))
        self.assertEqual((r2.status, r2.response), ("done", "Recovered answer"))

        self.assertTrue(any(isinstance(e, TranscriptRollbackEvent) for e in events_seen))
        self.assertEqual(len(provider.calls), 3)
        retried_items = provider.calls[2]["items"]
        self.assertTrue(provider.calls[2]["reset"])
        user_prompts = [it.content for it in retried_items if isinstance(it, UserItem)]
        self.assertEqual(user_prompts, ["First prompt", "IMPORTANT NEW USER PROMPT"])
        self.assertFalse(any(isinstance(it, CustomItem) and it.role == "summary" for it in retried_items))

    def test_transient_provider_error_retries_without_discarding_pending_edit(self) -> None:
        self.assertIsInstance(classify_provider_error("HTTP 429 rate limit exceeded"), ProviderTransientError)
        self.assertIsInstance(classify_provider_error("HTTP 503 service unavailable"), ProviderTransientError)
        self.assertIsInstance(classify_provider_error("EOF", stream_eof=True), ProviderTransientError)
        self.assertIsInstance(classify_provider_error("timed out", timed_out=True), ProviderTransientError)
        self.assertIsInstance(classify_provider_error("400 bad request: context length exceeded"), ProviderRequestError)

        provider = _ScriptedOutcomeProvider(
            [
                TurnResult(text="Turn 1 reply", tool_calls=[], usage=Usage(input_tokens=100, output_tokens=20)),
                ProviderTransientError("429 Too Many Requests"),
                TurnResult(text="Succeeded keeping edit", tool_calls=[], usage=Usage(input_tokens=80, output_tokens=15)),
            ]
        )
        events_seen: list[HarnessEvent] = []
        store = SessionStore(self.root / "home")

        async def _drive() -> RunFinishedEvent:
            with store.create(Config(workdir=str(self.root))) as session:
                engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                async for ev in engine.run_turn("First prompt"):
                    events_seen.append(ev)
                session.transcript.path.write_text(
                    json.dumps({"items": [{"role": "summary", "content": "KEEP_THIS_PRUNED_SUMMARY"}]}),
                    encoding="utf-8",
                )
                finished: RunFinishedEvent | None = None
                async for ev in engine.run_turn("Second prompt"):
                    events_seen.append(ev)
                    if isinstance(ev, RunFinishedEvent):
                        finished = ev
                assert finished is not None
                return finished

        r2 = asyncio.run(_drive())
        self.assertEqual((r2.status, r2.response), ("done", "Succeeded keeping edit"))
        self.assertFalse(any(isinstance(e, TranscriptRollbackEvent) for e in events_seen))
        self.assertEqual(len(provider.calls), 3)
        retried_items = provider.calls[2]["items"]
        self.assertTrue(
            any(isinstance(it, CustomItem) and it.content == "KEEP_THIS_PRUNED_SUMMARY" for it in retried_items)
        )
        user_prompts = [it.content for it in retried_items if isinstance(it, UserItem)]
        self.assertEqual(user_prompts, ["Second prompt"])

    def test_repair_open_calls_and_serialize(self) -> None:
        self.tm.append_assistant(
            "running",
            [{"id": "c9", "name": "shell", "command": "sleep 99", "description": "Sleep"}],
        )
        repaired = self.tm.repair_open_calls("[interrupted]")
        self.assertEqual(repaired, 1)
        self.assertEqual(self.tm.open_tool_calls(), [])
        text = serialize_items(self.tm.items)
        self.assertIn("[TOOL_CALL id=c9]", text)
        self.assertIn("[TOOL_RESULT call_id=c9 exit=-1]", text)

    def test_classify_provider_error_uses_word_boundaries_for_status_codes(self) -> None:
        # Substring false positives like 4000ms / 4130 / 4220 / port 5000 must not misclassify.
        self.assertIsInstance(
            classify_provider_error("request timed out after 4000ms"),
            ProviderTransientError,
        )
        self.assertIsInstance(
            classify_provider_error("connection refused on port 4000"),
            ProviderTransientError,
        )
        self.assertIsInstance(
            classify_provider_error("connection reset after 4130 bytes"),
            ProviderTransientError,
        )
        self.assertIsInstance(
            classify_provider_error("gateway timeout after 4220ms"),
            ProviderTransientError,
        )
        self.assertIsInstance(
            classify_provider_error("upstream failure on port 5000"),
            ProviderRequestError,
        )
        # Real HTTP status codes still classify accurately.
        self.assertIsInstance(classify_provider_error("HTTP 400 Bad Request"), ProviderRequestError)
        self.assertIsInstance(classify_provider_error("HTTP status=413"), ProviderRequestError)
        self.assertIsInstance(classify_provider_error("Error 422: unprocessable entity"), ProviderRequestError)
        self.assertIsInstance(
            classify_provider_error("400 Bad Request: invalid parameter 'timeout'"),
            ProviderRequestError,
        )
        self.assertIsInstance(classify_provider_error("HTTP 429"), ProviderTransientError)
        self.assertIsInstance(classify_provider_error("HTTP 502"), ProviderTransientError)
        self.assertIsInstance(classify_provider_error("HTTP 504"), ProviderTransientError)

    def test_double_fault_transient_then_request_error_rolls_back_pending_edit(self) -> None:
        provider = _ScriptedOutcomeProvider(
            [
                TurnResult(text="Turn 1 reply", tool_calls=[], usage=Usage(input_tokens=100, output_tokens=20)),
                ProviderTransientError("HTTP 503 service unavailable"),
                ProviderRequestError("HTTP 400 Bad Request: edited transcript invalid"),
                TurnResult(text="Recovered after rollback", tool_calls=[], usage=Usage(input_tokens=110, output_tokens=20)),
            ]
        )
        events_seen: list[HarnessEvent] = []
        store = SessionStore(self.root / "home_df")

        async def _drive() -> RunFinishedEvent:
            with store.create(Config(workdir=str(self.root))) as session:
                engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                async for ev in engine.run_turn("First prompt"):
                    events_seen.append(ev)
                session.transcript.path.write_text(
                    json.dumps({"items": [{"role": "summary", "content": "BROKEN_EDIT_FOR_MODEL"}]}),
                    encoding="utf-8",
                )
                finished: RunFinishedEvent | None = None
                async for ev in engine.run_turn("Second prompt"):
                    events_seen.append(ev)
                    if isinstance(ev, RunFinishedEvent):
                        finished = ev
                assert finished is not None
                return finished

        fin = asyncio.run(_drive())
        self.assertEqual((fin.status, fin.response), ("done", "Recovered after rollback"))
        self.assertTrue(any(isinstance(e, TranscriptRollbackEvent) for e in events_seen))
        self.assertEqual(len(provider.calls), 4)
        # Final call after rollback must preserve both First prompt and Second prompt and drop broken edit!
        final_items = provider.calls[3]["items"]
        self.assertEqual([it.content for it in final_items if isinstance(it, UserItem)], ["First prompt", "Second prompt"])
        self.assertFalse(any(isinstance(it, CustomItem) and it.content == "BROKEN_EDIT_FOR_MODEL" for it in final_items))

    def test_double_fault_transient_then_transient_preserves_pending_edit(self) -> None:
        provider = _ScriptedOutcomeProvider(
            [
                TurnResult(text="Turn 1 reply", tool_calls=[], usage=Usage(input_tokens=100, output_tokens=20)),
                ProviderTransientError("HTTP 503 service unavailable"),
                ProviderTransientError("HTTP 503 still overloaded"),
            ]
        )
        events_seen: list[HarnessEvent] = []
        store = SessionStore(self.root / "home_df_tr")

        async def _drive() -> tuple[RunFinishedEvent, list[TranscriptItem]]:
            with store.create(Config(workdir=str(self.root))) as session:
                engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                async for ev in engine.run_turn("First prompt"):
                    events_seen.append(ev)
                session.transcript.path.write_text(
                    json.dumps({"items": [{"role": "summary", "content": "KEEP_ME_ON_OUTAGE"}]}),
                    encoding="utf-8",
                )
                finished: RunFinishedEvent | None = None
                async for ev in engine.run_turn("Second prompt"):
                    events_seen.append(ev)
                    if isinstance(ev, RunFinishedEvent):
                        finished = ev
                assert finished is not None
                return finished, list(session.transcript.items)

        fin, items = asyncio.run(_drive())
        self.assertEqual(fin.status, "error")
        self.assertFalse(any(isinstance(e, TranscriptRollbackEvent) for e in events_seen))
        self.assertTrue(any(isinstance(it, CustomItem) and it.content == "KEEP_ME_ON_OUTAGE" for it in items))


if __name__ == "__main__":
    unittest.main()
