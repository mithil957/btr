"""Unit tests for AgyProvider usage accounting (uncached + cached) and resolved model tracking."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from btr.agent import Agent
from btr.memory import MemoryReader
from btr.providers.agy import AgyProvider, _parse_action_payload
from btr.providers.base import Provider, TurnResult, Usage


class _FakeStdout:
    def __init__(self, lines: list[str]) -> None:
        self._lines = list(lines)

    def __iter__(self):
        return iter(self._lines)

    def close(self) -> None:
        pass

    @property
    def closed(self) -> bool:
        return False


class _FakeStdin:
    def __init__(self) -> None:
        self.written: list[str] = []
        self.closed = False

    def write(self, data: str) -> int:
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeProc:
    def __init__(self, stdout_lines: list[str]) -> None:
        self.stdin = _FakeStdin()
        self.stdout = _FakeStdout(stdout_lines)
        self.stderr = _FakeStdout([])
        self._rc = None

    def poll(self):
        return self._rc

    def terminate(self) -> None:
        self._rc = 0

    def wait(self, timeout=None) -> int:
        self._rc = 0
        return 0


class TestAgyProvider(unittest.TestCase):
    def test_usage_adds_cache_read_to_uncached_input_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            provider = AgyProvider(home=Path(tmp), cleanup_sessions=False)
            lines = [
                json.dumps({"event": "init", "conversation_id": "conv-abc"}),
                json.dumps({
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
                }),
                json.dumps({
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
                }),
            ]
            fake_proc = _FakeProc(lines)
            with (
                mock.patch.object(provider, "_start_proc", return_value=fake_proc),
                mock.patch(
                    "btr.providers.agy._read_latest_transcript_meta",
                    return_value=("deep thought", "gemini-4-neon-xhigh"),
                ),
            ):
                provider._proc = fake_proc
                res = provider.step([{"role": "user", "content": "hi"}], session_header="[SESSION CONTEXT]", reset=True)

            self.assertEqual(res.text, "All done")
            self.assertEqual(res.tool_calls, [])
            self.assertEqual(res.model, "gemini-4-neon-xhigh")
            self.assertEqual(res.thoughts, "deep thought")
            # Total prompt context = uncached (3400) + cached (9111) = 12511
            self.assertEqual(res.usage.input_tokens, 12511)
            self.assertEqual(res.usage.cached_tokens, 9111)
            self.assertEqual(res.usage.output_tokens, 1078)
            self.assertEqual(res.usage.thinking_tokens, 400)

    def test_agent_persists_resolved_model_into_meta_and_memory_db(self) -> None:
        class _ModelProvider(Provider):
            name = "agy"

            def step(self, items, *, session_header, reset=False) -> TurnResult:
                return TurnResult(
                    text="Done",
                    tool_calls=[],
                    usage=Usage(input_tokens=12511, cached_tokens=9111, output_tokens=50),
                    model="gemini-4-neon-xhigh",
                    provider_session_id="agy-conv-1",
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            agent = Agent(workdir=root, home=root / "home", provider=_ModelProvider())
            try:
                status, _ = agent.submit("Hello")
            finally:
                agent.close()

            self.assertEqual(status, "done")
            self.assertEqual(agent.meta["model"], "gemini-4-neon-xhigh")
            self.assertEqual(agent.meta["last_context_tokens"], 12511)
            self.assertEqual(agent.meta["input_tokens"], 12511)
            self.assertEqual(agent.meta["cached_tokens"], 9111)

            with MemoryReader(root / "home" / "memory.db") as reader:
                row = reader.query("SELECT model FROM sessions WHERE session_id = '%s'" % agent.session_id)
                self.assertEqual(row["rows"], [["gemini-4-neon-xhigh"]])

    def test_parse_action_payload_fallback(self) -> None:
        msg, calls = _parse_action_payload({"response": '{"message": "ok", "tool_calls": []}'})
        self.assertEqual(msg, "ok")
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
