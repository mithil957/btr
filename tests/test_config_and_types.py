"""Tests for typed TOML configuration, validation bounds, core domain types, and protocols."""
from __future__ import annotations

import asyncio
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from typing import assert_never

from btr.config import (
    Config,
    dumps_config_toml,
    ensure_home,
    load_config,
    save_config,
)
from btr.engine import TurnEngine
from btr.events import (
    HarnessEvent,
    ModelCallEvent,
    ProgressEvent,
    RunFinishedEvent,
    StreamResetEvent,
    TextDeltaEvent,
    ThoughtDeltaEvent,
    ThoughtEvent,
    ToolEndEvent,
    ToolStartEvent,
    TranscriptEditErrorEvent,
    TranscriptEditEvent,
    TranscriptRollbackEvent,
    TurnDoneEvent,
)
from btr.protocols import Provider as ProviderProtocol
from btr.protocols import ShellExecutor as ShellExecutorProtocol
from btr.providers.base import Provider, ToolCall, TurnResult, Usage
from btr.registry import create_shell
from btr.session import SessionStore
from btr.shell import PosixBashExecutor, PowerShellExecutor
from btr.types import (
    AssistantItem,
    CustomItem,
    EventRecord,
    EventType,
    HarnessNote,
    ProviderKind,
    ReasoningEffort,
    SessionMeta,
    SessionStatus,
    ShellKind,
    ToolResultItem,
    TranscriptItem,
    UserItem,
)


class _RecordingProvider(Provider):
    name = "mock"

    def __init__(self, turns: list[TurnResult] | None = None) -> None:
        self.turns = list(turns or [])
        self.calls: list[list[object]] = []

    async def step(self, items, *, session_header: str, reset: bool = False) -> TurnResult:
        self.calls.append(list(items))
        if self.turns:
            return self.turns.pop(0)
        return TurnResult(text="done", tool_calls=[], usage=Usage())


def _describe_event(ev: HarnessEvent) -> str:
    match ev:
        case ModelCallEvent(turn=t):
            return f"call:{t}"
        case ThoughtDeltaEvent(text=t):
            return f"thought_delta:{t}"
        case ThoughtEvent(text=t):
            return f"thought:{t}"
        case TextDeltaEvent(text=t):
            return f"text_delta:{t}"
        case StreamResetEvent(reason=r):
            return f"stream_reset:{r}"
        case ProgressEvent(text=t):
            return f"progress:{t}"
        case ToolStartEvent(index=i):
            return f"start:{i}"
        case ToolEndEvent(exit_code=rc):
            return f"end:{rc}"
        case TranscriptEditEvent(when=w):
            return f"edit:{w}"
        case TranscriptEditErrorEvent(error=e):
            return f"edit_err:{e}"
        case TranscriptRollbackEvent(error=e):
            return f"rollback:{e}"
        case TurnDoneEvent(turn=t):
            return f"done:{t}"
        case RunFinishedEvent(status=s):
            return f"finished:{s}"
        case _ as unreachable:
            assert_never(unreachable)


def _describe_transcript_item(item: TranscriptItem) -> str:
    match item:
        case UserItem(content=c):
            return f"user:{c}"
        case AssistantItem(content=c):
            return f"assistant:{c}"
        case ToolResultItem(call_id=cid):
            return f"tool:{cid}"
        case HarnessNote(content=c):
            return f"harness:{c}"
        case CustomItem(role=r):
            return f"custom:{r}"
        case _ as unreachable:
            assert_never(unreachable)


class TestConfigTomlAndValidation(unittest.TestCase):
    def test_ensure_home_creates_config_toml_and_ignores_legacy_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "btr_home"
            home.mkdir(parents=True)
            # Legacy v0.1 config.json must be completely ignored.
            (home / "config.json").write_text('{"max_turns": 7, "model": "legacy-model"}\n', encoding="utf-8")

            ensure_home(home)
            self.assertTrue((home / "config.toml").is_file())

            cfg = load_config(home)
            self.assertEqual(cfg.max_turns, 100)
            self.assertIsNone(cfg.model)

    def test_toml_roundtrip_and_global_session_layering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            sess = home / "sessions" / "s1"
            sess.mkdir(parents=True)

            global_cfg = Config(
                provider=ProviderKind.COPILOT,
                shell=ShellKind.BASH,
                model="gpt-5",
                reasoning_effort=ReasoningEffort.HIGH,
                shell_timeout_s=90,
                provider_timeout_s=450,
                tool_output_max_chars=0,
                max_turns=0,
                status_line=False,
                show_thinking=False,
                cleanup_sessions=False,
                env_scrub_secrets=True,
            )
            toml_text = dumps_config_toml(global_cfg, comment_none=True)
            parsed = tomllib.loads(toml_text)
            self.assertEqual(parsed["max_turns"], 0)
            self.assertEqual(parsed["tool_output_max_chars"], 0)
            save_config(home / "config.toml", global_cfg, comment_none=True)

            # Session config explicitly clears `model` back to None via empty string `model = ""`.
            session_cfg = global_cfg.with_overrides(model=None, workdir=str(Path(tmp) / "work"), max_turns=12)
            save_config(sess / "config.toml", session_cfg, comment_none=False)

            merged = load_config(home, sess)
            self.assertEqual(merged.provider, ProviderKind.COPILOT)
            self.assertEqual(merged.shell, ShellKind.BASH)
            self.assertIsNone(merged.model)
            self.assertEqual(merged.reasoning_effort, ReasoningEffort.HIGH)
            self.assertEqual(merged.workdir, str(Path(tmp) / "work"))
            self.assertEqual(merged.shell_timeout_s, 90)
            self.assertEqual(merged.provider_timeout_s, 450)
            self.assertEqual(merged.tool_output_max_chars, 0)
            self.assertEqual(merged.max_turns, 12)
            self.assertFalse(merged.status_line)
            self.assertFalse(merged.show_thinking)
            self.assertFalse(merged.cleanup_sessions)
            self.assertTrue(merged.env_scrub_secrets)

    def test_timeout_bounds_and_invalid_types_raise_value_error(self) -> None:
        for bad_timeout in (0, -1, -100, True, False, "10"):
            with self.assertRaises(ValueError):
                Config.from_mapping({"shell_timeout_s": bad_timeout})
            with self.assertRaises(ValueError):
                Config.from_mapping({"provider_timeout_s": bad_timeout})
        with self.assertRaises(ValueError):
            Config(shell_timeout_s=0)
        with self.assertRaises(ValueError):
            Config(provider_timeout_s=0)

        with self.assertRaises(ValueError):
            Config(max_turns=-1)
        with self.assertRaises(ValueError):
            Config(tool_output_max_chars=-5)
        with self.assertRaises(ValueError):
            Config.from_mapping({"max_turns": True})
        with self.assertRaises(ValueError):
            Config.from_mapping({"provider": "nonexistent"})
        with self.assertRaises(ValueError):
            Config.from_mapping({"shell": "fish"})

        # Bad config.toml fails fast instead of silently falling back to defaults.
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            (home / "config.toml").write_text("shell_timeout_s = 0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(home)

    def test_falsy_zero_max_turns_stops_immediately_without_calling_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            provider = _RecordingProvider()
            store = SessionStore(root / "home")

            async def _run() -> tuple[RunFinishedEvent, Path]:
                with store.create(Config(workdir=str(root), max_turns=0)) as session:
                    engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                    finished: RunFinishedEvent | None = None
                    async for ev in engine.run_turn("Should not execute any turns"):
                        if isinstance(ev, RunFinishedEvent):
                            finished = ev
                    assert finished is not None
                    return finished, session.session_dir

            finished, sdir = asyncio.run(_run())
            self.assertEqual(finished.status, "stopped_max_turns")
            self.assertIn("max_turns=0", finished.response)
            self.assertEqual(len(provider.calls), 0)
            self.assertTrue((sdir / "config.toml").is_file())
            self.assertFalse((sdir / "config.json").exists())

    def test_falsy_zero_tool_output_max_chars_disables_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmd = 'Write-Output ("X" * 50000)' if os.name == "nt" else 'python3 -c \'print("X" * 50000)\''
            if os.name != "nt":
                cmd = '"$BTR_PYTHON" -c \'print("X" * 50000)\''
            provider = _RecordingProvider([
                TurnResult(
                    text="Running big output.",
                    tool_calls=[ToolCall(id="c1", name="shell", command=cmd, description="Emit 50k chars")],
                    usage=Usage(input_tokens=100, output_tokens=20),
                ),
                TurnResult(text="Done.", tool_calls=[], usage=Usage(input_tokens=200, output_tokens=10)),
            ])
            store = SessionStore(root / "home")

            async def _run() -> tuple[RunFinishedEvent, list[ToolResultItem]]:
                with store.create(Config(workdir=str(root), tool_output_max_chars=0)) as session:
                    engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                    finished: RunFinishedEvent | None = None
                    async for ev in engine.run_turn("Emit lots of output"):
                        if isinstance(ev, RunFinishedEvent):
                            finished = ev
                    assert finished is not None
                    tool_items = [it for it in session.transcript.items if isinstance(it, ToolResultItem)]
                    return finished, tool_items

            finished, tool_items = asyncio.run(_run())
            self.assertEqual(finished.status, "done")
            self.assertEqual(finished.response, "Done.")
            self.assertEqual(len(tool_items), 1)
            output = tool_items[0].output
            self.assertNotIn("chars truncated", output)
            self.assertGreaterEqual(output.count("X"), 50_000)


class TestCoreDomainTypesAndProtocols(unittest.TestCase):
    def test_transcript_item_sum_type_and_serialization(self) -> None:
        tc = ToolCall(id="c1", name="shell", command="ls", description="List files", timeout_s=30)
        items: list[TranscriptItem] = [
            UserItem(id="u1", content="hello"),
            AssistantItem(id="a1", content="running", tool_calls=(tc,)),
            ToolResultItem(id="t1", call_id="c1", command="ls", exit_code=0, output="ok\n", output_path="/tmp/o.txt"),
            HarnessNote(id="h1", content="[btr] note"),
            CustomItem(role="summary", data={"content": "compressed", "turns": 5}),
        ]
        self.assertEqual(
            [_describe_transcript_item(i) for i in items],
            ["user:hello", "assistant:running", "tool:c1", "harness:[btr] note", "custom:summary"],
        )
        self.assertEqual(items[1].to_dict()["tool_calls"][0]["timeout_s"], 30)
        self.assertEqual(items[4].to_dict(), {"role": "summary", "content": "compressed", "turns": 5})
        with self.assertRaises(ValueError):
            CustomItem(role="   ", data={})

    def test_event_record_and_session_meta_roundtrip(self) -> None:
        rec = EventRecord(
            session_id="s1",
            seq=4,
            ts="2026-12-18T12:00:00.000Z",
            source="btr",
            event_type=EventType.USER,
            role="user",
            content="hi",
            payload_json="{}",
        )
        self.assertEqual(
            rec.to_row(),
            ("s1", 4, "2026-12-18T12:00:00.000Z", "btr", "user", "user", "hi", "{}"),
        )

        meta = SessionMeta(
            session_id="s1",
            workdir="/tmp/w",
            title="Demo",
            status=SessionStatus.RUNNING,
            provider_session_ids=("p1", "p2"),
        )
        restored = SessionMeta.from_dict(meta.to_dict())
        self.assertEqual(restored, meta)

    def test_harness_events_and_protocol_conformance(self) -> None:
        tc = ToolCall(id="c1", name="shell", command="true", description="noop")
        events: list[HarnessEvent] = [
            ModelCallEvent(turn=1, reset=True),
            ThoughtEvent(text="thinking"),
            ProgressEvent(text="step"),
            ToolStartEvent(index=1, call=tc, output_path="/tmp/out.txt"),
            ToolEndEvent(index=1, call=tc, exit_code=0, duration_s=0.01, killed=False, output="[exit 0, 0.0s]"),
            TranscriptEditEvent(when="mid_turn", items_before=4, items_after=2, tail_kept=1, bytes_before=500, bytes_after=200),
            TranscriptEditErrorEvent(when="mid_turn", error="bad json"),
            TranscriptRollbackEvent(error="400 bad request"),
            TurnDoneEvent(turn=1, meter="[btr] turn 1", tool_calls=1, usage=Usage(input_tokens=10)),
            RunFinishedEvent(status="done", response="ok", turns=1, tool_calls=1, transcript_edits=0),
        ]
        self.assertEqual(len([_describe_event(e) for e in events]), 10)

        self.assertIsInstance(_RecordingProvider(), ProviderProtocol)
        self.assertIsInstance(PosixBashExecutor(), ShellExecutorProtocol)
        self.assertIsInstance(PowerShellExecutor(), ShellExecutorProtocol)


if __name__ == "__main__":
    unittest.main()
