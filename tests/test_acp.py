"""Tests for Ticket 13: zero-dependency `btr acp` JSON-RPC 2.0 stdio adapter."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from btr.acp import ACP_PROTOCOL_VERSION, AcpServer, extract_prompt_text
from btr.config import Config
from btr.events import TextDeltaEvent, ThoughtDeltaEvent
from btr.protocols import StreamStepItem
from btr.providers.base import Provider, ToolCall, TurnResult, Usage
from btr.types import TranscriptItem


class _StreamingMockProvider(Provider):
    """Streaming test provider exercising thought deltas, tool calls, and cancellation."""

    name = "mock-stream"

    def __init__(self, turns: list[tuple[list[str], list[str], TurnResult]] | None = None, *, stall: bool = False) -> None:
        self.turns = list(turns or [])
        self.stall = stall
        self.cancelled = False

    async def stream_step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> AsyncIterator[StreamStepItem]:
        if self.stall:
            yield ThoughtDeltaEvent(text="working...")
            await asyncio.sleep(30)
        if not self.turns:
            yield TextDeltaEvent(text="Done.")
            yield TurnResult(text="Done.", tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5))
            return
        thoughts, texts, res = self.turns.pop(0)
        for th in thoughts:
            yield ThoughtDeltaEvent(text=th)
        for tx in texts:
            yield TextDeltaEvent(text=tx)
        yield res

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        res: TurnResult | None = None
        async for chunk in self.stream_step(items, session_header=session_header, reset=reset):
            if isinstance(chunk, TurnResult):
                res = chunk
        assert res is not None
        return res

    def cancel(self) -> None:
        self.cancelled = True


class TestAcpAdapter(unittest.TestCase):
    def test_extract_prompt_text_blocks(self) -> None:
        txt = extract_prompt_text(
            [
                {"type": "text", "text": "Inspect this file"},
                {"type": "resource", "resource": {"uri": "file:///a.py", "text": "print(1)"}},
                {"type": "resource_link", "uri": "file:///b.py", "name": "b.py"},
            ]
        )
        self.assertIn("Inspect this file", txt)
        self.assertIn("[Resource: file:///a.py]\nprint(1)", txt)
        self.assertIn("[Resource: b.py (file:///b.py)]", txt)

    def test_full_acp_lifecycle_tools_streaming_slash_commands_and_session_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            (work / "hello.txt").write_text("ACP_TOOL_OK\n", encoding="utf-8")

            provider = _StreamingMockProvider(
                [
                    (
                        ["Checking hello.txt"],
                        ["Reading file..."],
                        TurnResult(
                            text="Reading file...",
                            tool_calls=[
                                ToolCall(
                                    id="tc_acp_1",
                                    name="shell",
                                    command="cat hello.txt",
                                    description="Read hello.txt",
                                )
                            ],
                            usage=Usage(input_tokens=100, cached_tokens=20, output_tokens=30),
                            thoughts="Checking hello.txt",
                        ),
                    ),
                    (
                        [],
                        ["Contents: ", "ACP_TOOL_OK"],
                        TurnResult(
                            text="Contents: ACP_TOOL_OK",
                            tool_calls=[],
                            usage=Usage(input_tokens=140, cached_tokens=80, output_tokens=15),
                        ),
                    ),
                ]
            )

            sent: list[dict[str, Any]] = []

            def _factory(*, home: Path, config: Config, shell_name: str) -> Provider:
                return provider

            server = AcpServer(
                home=home,
                provider_factory=_factory,
                write_line=lambda ln: sent.append(json.loads(ln)),
            )

            async def _drive() -> None:
                try:
                    # 1. initialize
                    await server.handle_line(
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
                    )
                    init_resp = next(m for m in sent if m.get("id") == 1)
                    self.assertEqual(init_resp["result"]["protocolVersion"], ACP_PROTOCOL_VERSION)
                    self.assertTrue(init_resp["result"]["agentCapabilities"]["loadSession"])
                    self.assertEqual(init_resp["result"]["agentInfo"]["name"], "btr")

                    # 2. session/new
                    await server.handle_line(
                        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(work)}})
                    )
                    new_resp = next(m for m in sent if m.get("id") == 2)
                    sid = new_resp["result"]["sessionId"]
                    self.assertTrue(sid)

                    # Verify available_commands_update advertised btr slash commands!
                    cmd_updates = [
                        m["params"]["update"]
                        for m in sent
                        if m.get("method") == "session/update"
                        and m["params"]["update"].get("sessionUpdate") == "available_commands_update"
                    ]
                    self.assertTrue(cmd_updates)
                    cmd_names = {c["name"] for c in cmd_updates[-1]["availableCommands"]}
                    self.assertTrue({"fork", "rewind", "rename", "model", "export", "context"}.issubset(cmd_names))

                    # 3. session/prompt (multi-turn with real shell tool call + streaming deltas!)
                    await server.handle_line(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 3,
                                "method": "session/prompt",
                                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Read hello.txt"}]},
                            }
                        )
                    )
                    await asyncio.gather(*list(server._active_prompts.values()))

                    p_resp = next(m for m in sent if m.get("id") == 3)
                    self.assertEqual(p_resp["result"]["stopReason"], "end_turn")

                    updates = [m["params"]["update"] for m in sent if m.get("method") == "session/update"]
                    self.assertTrue(
                        any(
                            u.get("sessionUpdate") == "tool_call"
                            and u.get("toolCallId") == "tc_acp_1"
                            and u.get("status") == "in_progress"
                            for u in updates
                        )
                    )
                    self.assertTrue(
                        any(
                            u.get("sessionUpdate") == "tool_call_update"
                            and u.get("toolCallId") == "tc_acp_1"
                            and u.get("status") == "completed"
                            and "ACP_TOOL_OK" in u["rawOutput"]["output"]
                            for u in updates
                        )
                    )
                    streamed_chunks = [
                        u["content"]["text"]
                        for u in updates
                        if u.get("sessionUpdate") == "agent_message_chunk"
                    ]
                    self.assertIn("Contents: ", streamed_chunks)
                    self.assertIn("ACP_TOOL_OK", streamed_chunks)

                    # 4. Slash commands: /rename, /model, /export, /fork, /rewind
                    export_path = root / "acp_export.md"
                    for req_id, cmd_text in (
                        (4, "/rename ACP Demo"),
                        (5, "/model gemini-4-neon"),
                        (6, f"/export {export_path}"),
                        (7, "/fork ACP Forked"),
                        (8, "/rewind 1"),
                    ):
                        await server.handle_line(
                            json.dumps(
                                {
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "method": "session/prompt",
                                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": cmd_text}]},
                                }
                            )
                        )
                        await asyncio.gather(*list(server._active_prompts.values()))
                        resp = next(m for m in sent if m.get("id") == req_id)
                        self.assertEqual(resp["result"]["stopReason"], "end_turn")

                    self.assertTrue(export_path.is_file())
                    self.assertIn("Read hello.txt", export_path.read_text(encoding="utf-8"))
                    forked_sid = next(m for m in sent if m.get("id") == 7)["result"]["_meta"]["forkedSessionId"]
                    self.assertNotEqual(forked_sid, sid)

                    # 5. session/load replays original saved session cleanly in a fresh server!
                    await server.aclose()
                    sent2: list[dict[str, Any]] = []
                    server2 = AcpServer(
                        home=home,
                        provider_factory=_factory,
                        write_line=lambda ln: sent2.append(json.loads(ln)),
                    )
                    try:
                        await server2.handle_line(
                            json.dumps(
                                {
                                    "jsonrpc": "2.0",
                                    "id": 9,
                                    "method": "session/load",
                                    "params": {"sessionId": sid, "cwd": str(work)},
                                }
                            )
                        )
                        load_resp = next(m for m in sent2 if m.get("id") == 9)
                        self.assertEqual(load_resp["result"], {})
                        replayed = [
                            m["params"]["update"]
                            for m in sent2
                            if m.get("method") == "session/update"
                            and m["params"]["update"].get("sessionUpdate") in ("user_message_chunk", "agent_message_chunk")
                        ]
                        self.assertTrue(any("Read hello.txt" in u["content"]["text"] for u in replayed))
                    finally:
                        await server2.aclose()
                finally:
                    await server.aclose()

            asyncio.run(_drive())

    def test_session_cancel_stops_in_flight_prompt_and_returns_cancelled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stalling_prov = _StreamingMockProvider(stall=True)
            sent: list[dict[str, Any]] = []
            server = AcpServer(
                home=root / "home",
                provider_factory=lambda *, home, config, shell_name: stalling_prov,
                write_line=lambda ln: sent.append(json.loads(ln)),
            )

            async def _drive() -> None:
                try:
                    await server.handle_line(
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": str(root)}})
                    )
                    sid = next(m for m in sent if m.get("id") == 1)["result"]["sessionId"]
                    await server.handle_line(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 2,
                                "method": "session/prompt",
                                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Hang forever"}]},
                            }
                        )
                    )
                    await asyncio.sleep(0.05)
                    await server.handle_line(
                        json.dumps({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}})
                    )
                    await asyncio.gather(*list(server._active_prompts.values()), return_exceptions=True)
                    resp = next(m for m in sent if m.get("id") == 2)
                    self.assertEqual(resp["result"]["stopReason"], "cancelled")
                    self.assertTrue(stalling_prov.cancelled)
                finally:
                    await server.aclose()

            asyncio.run(_drive())

    def test_subprocess_pipe_smoke_test_and_zero_deps(self) -> None:
        """Drive real `python -m btr --home <tmp> acp` over stdin/stdout pipes."""
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            work = Path(tmp) / "work"
            work.mkdir()
            requests = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}),
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(work)}}),
                    json.dumps({"jsonrpc": "2.0", "id": 3, "method": "unknown/method", "params": {}}),
                ]
            ) + "\n"
            proc = subprocess.run(
                [sys.executable, "-m", "btr", "--home", str(home), "acp"],
                input=requests,
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            msgs = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            by_id = {m["id"]: m for m in msgs if "id" in m}
            self.assertEqual(by_id[1]["result"]["protocolVersion"], 1)
            self.assertIn("sessionId", by_id[2]["result"])
            self.assertEqual(by_id[3]["error"]["code"], -32601)
            # Verify ACP module imports zero third-party deps (no httpx).
            chk = subprocess.run(
                [sys.executable, "-c", "import sys, btr.acp; assert 'httpx' not in sys.modules"],
                check=True,
            )
            self.assertEqual(chk.returncode, 0)


if __name__ == "__main__":
    unittest.main()
