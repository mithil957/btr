"""Unit tests for async AgyProvider: usage accounting, shell-specific schema, isolated runtimes, timeout, and tailer."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from btr.config import Config
from btr.engine import TurnEngine
from btr.events import RunFinishedEvent
from btr.memory import MemoryReader
from btr.providers.base import Provider, ProviderTransientError, TurnResult, Usage
from btr.registry import create_shell
from btr.session import SessionStore
from btr_extras.providers.agy import (
    AgyProvider,
    _AgyTranscriptTailer,
    _parse_action_payload,
    ensure_agy_runtime,
)


class _FakeAsyncReader:
    def __init__(self, lines: list[str], *, stall_after: bool = False) -> None:
        self._lines = [(ln + "\n").encode("utf-8") for ln in lines]
        self._stall_after = stall_after

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.pop(0)
        if self._stall_after:
            await asyncio.sleep(60)
        return b""


class _FakeAsyncWriter:
    def __init__(self) -> None:
        self.written: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        self.written.append(data)

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeAsyncProc:
    def __init__(self, stdout_lines: list[str], *, stall_after: bool = False) -> None:
        self.stdin = _FakeAsyncWriter()
        self.stdout = _FakeAsyncReader(stdout_lines, stall_after=stall_after)
        self.stderr = _FakeAsyncReader([])
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class TestAgyProvider(unittest.TestCase):
    def test_dynamic_schema_and_isolated_runtime_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            r_bash, a_bash, s_bash = ensure_agy_runtime(home, shell_name="bash -c")
            r_pwsh, a_pwsh, s_pwsh = ensure_agy_runtime(home, shell_name="pwsh")
            r_custom, _, _ = ensure_agy_runtime(home, prompt_text="Custom prompt", shell_name="bash -c")

            self.assertNotEqual(r_bash, r_pwsh)
            self.assertNotEqual(r_bash, r_custom)
            self.assertTrue(a_bash.is_file() and a_pwsh.is_file())

            bash_schema = json.loads(s_bash.read_text(encoding="utf-8"))
            pwsh_schema = json.loads(s_pwsh.read_text(encoding="utf-8"))
            self.assertIn("bash -c", bash_schema["properties"]["tool_calls"]["items"]["properties"]["command"]["description"])
            self.assertIn("pwsh", pwsh_schema["properties"]["tool_calls"]["items"]["properties"]["command"]["description"])

    def test_incremental_transcript_tailer_tracks_byte_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp) / "brain"
            logs = brain / "conv-tail" / ".system_generated" / "logs"
            logs.mkdir(parents=True)
            tpath = logs / "transcript.jsonl"

            turn1 = json.dumps({"type": "PLANNER_RESPONSE", "step_index": 1, "model": "gemini-4-neon", "thinking": "Thought one"})
            tpath.write_text(turn1 + "\n", encoding="utf-8")

            tailer = _AgyTranscriptTailer("conv-tail", brain_root=brain)
            th1, mod1 = tailer.read_new()
            self.assertEqual(th1, "Thought one")
            self.assertEqual(mod1, "gemini-4-neon")
            offset1 = tailer.byte_offset
            self.assertEqual(offset1, tpath.stat().st_size)

            # Second read without new bytes returns empty thoughts and keeps resolved model.
            th_empty, mod_keep = tailer.read_new()
            self.assertEqual(th_empty, "")
            self.assertEqual(mod_keep, "gemini-4-neon")

            # Append Turn 2 + a partial trailing line -> reads ONLY Turn 2, stops before partial line.
            turn2 = json.dumps({"type": "PLANNER_RESPONSE", "step_index": 2, "model": "gemini-4-neon", "thinking": "Thought two"})
            partial = '{"type": "PLANNER_RESPONSE", "step_index": 3, "thinking": "Thou'
            with tpath.open("a", encoding="utf-8") as f:
                f.write(turn2 + "\n" + partial)

            th2, _ = tailer.read_new()
            self.assertEqual(th2, "Thought two")
            self.assertEqual(tailer.byte_offset, offset1 + len((turn2 + "\n").encode("utf-8")))

            # Finish partial line -> picks up Turn 3 cleanly.
            with tpath.open("a", encoding="utf-8") as f:
                f.write('ght three"}\n')
            th3, _ = tailer.read_new()
            self.assertEqual(th3, "Thought three")

    def test_usage_adds_cache_read_to_uncached_input_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp) / "brain"
            logs = brain / "conv-abc" / ".system_generated" / "logs"
            logs.mkdir(parents=True)
            (logs / "transcript.jsonl").write_text(
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "step_index": 10,
                        "model": "gemini-4-neon-xhigh",
                        "thinking": "deep thought",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            provider = AgyProvider(home=Path(tmp), cleanup_sessions=False, agy_brain_root=brain)
            lines = [
                json.dumps({"event": "init", "conversation_id": "conv-abc"}),
                json.dumps(
                    {
                        "event": "step_update",
                        "step_update": {
                            "conversation_id": "conv-abc",
                            "step_index": 10,
                            "state": "DONE",
                            "step_type": "agent_response",
                            "usage": {
                                "input_tokens": 3400,
                                "cache_read_tokens": 9111,
                                "output_tokens": 1078,
                                "thinking_tokens": 400,
                            },
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "conversation_id": "conv-abc",
                            "status": "SUCCESS",
                            "structured_output": {"message": "All done", "tool_calls": []},
                            "usage": {
                                "input_tokens": 17697,
                                "cache_read_tokens": 19501,
                                "output_tokens": 3280,
                                "thinking_tokens": 1982,
                            },
                        },
                    }
                ),
            ]
            fake_proc = _FakeAsyncProc(lines)

            async def _run() -> TurnResult:
                with mock.patch("btr.providers.agy.asyncio.create_subprocess_exec", return_value=fake_proc):
                    res = await provider.step(
                        [{"role": "user", "content": "hi"}],
                        session_header="[SESSION CONTEXT]",
                        reset=True,
                    )
                    await provider.close()
                    return res

            res = asyncio.run(_run())
            self.assertEqual(res.text, "All done")
            self.assertEqual(res.tool_calls, [])
            self.assertEqual(res.model, "gemini-4-neon-xhigh")
            self.assertEqual(res.thoughts, "deep thought")
            self.assertEqual(res.usage.input_tokens, 12511)
            self.assertEqual(res.usage.cached_tokens, 9111)
            self.assertEqual(res.usage.output_tokens, 1078)
            self.assertEqual(res.usage.thinking_tokens, 400)

    def test_timeout_raises_provider_transient_error_and_closes_proc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            provider = AgyProvider(home=Path(tmp), cleanup_sessions=False, timeout_s=1)
            stalled_proc = _FakeAsyncProc([], stall_after=True)

            async def _run() -> None:
                with (
                    mock.patch("btr.providers.agy.asyncio.create_subprocess_exec", return_value=stalled_proc),
                    self.assertRaises(ProviderTransientError) as cm,
                ):
                    await provider.step(
                        [{"role": "user", "content": "hi"}],
                        session_header="[SESSION CONTEXT]",
                        reset=True,
                    )
                self.assertIn("timed out", str(cm.exception))
                self.assertTrue(stalled_proc.terminated)
                self.assertIsNone(provider._proc)

            asyncio.run(_run())

    def test_agent_persists_resolved_model_into_meta_and_memory_db(self) -> None:
        class _ModelProvider(Provider):
            name = "agy"

            async def step(self, items, *, session_header, reset=False) -> TurnResult:
                return TurnResult(
                    text="Done",
                    tool_calls=[],
                    usage=Usage(input_tokens=12511, cached_tokens=9111, output_tokens=50),
                    model="gemini-4-neon-xhigh",
                    provider_session_id="agy-conv-1",
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SessionStore(root / "home")

            async def _run() -> tuple[RunFinishedEvent, str, str, int, int, int]:
                with store.create(Config(workdir=str(root))) as session:
                    engine = TurnEngine(session=session, provider=_ModelProvider(), shell=create_shell())
                    finished: RunFinishedEvent | None = None
                    async for ev in engine.run_turn("Hello"):
                        if isinstance(ev, RunFinishedEvent):
                            finished = ev
                    assert finished is not None
                    m = session.meta
                    return (
                        finished,
                        session.session_id,
                        m.model,
                        m.last_context_tokens,
                        m.input_tokens,
                        m.cached_tokens,
                    )

            finished, sid, model, last_ctx, inp, cached = asyncio.run(_run())
            self.assertEqual(finished.status, "done")
            self.assertEqual(model, "gemini-4-neon-xhigh")
            self.assertEqual(last_ctx, 12511)
            self.assertEqual(inp, 12511)
            self.assertEqual(cached, 9111)

            with MemoryReader(root / "home" / "memory.db") as reader:
                row = reader.query(f"SELECT model FROM sessions WHERE session_id = '{sid}'")
                self.assertEqual(row["rows"], [["gemini-4-neon-xhigh"]])

    def test_parse_action_payload_fallback(self) -> None:
        msg, calls = _parse_action_payload({"response": '{"message": "ok", "tool_calls": []}'})
        self.assertEqual(msg, "ok")
        self.assertEqual(calls, [])

        # Plain non-action JSON must NOT be swallowed as empty reply!
        msg2, calls2 = _parse_action_payload({"response": '{"host": "localhost", "port": 5432}'})
        self.assertEqual(msg2, '{"host": "localhost", "port": 5432}')
        self.assertEqual(calls2, [])


if __name__ == "__main__":
    unittest.main()
