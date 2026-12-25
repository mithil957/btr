"""Tests for v0.6 daily-driver harness gaps (Ticket 23): Anthropic, Responses API, meter folding, workspace-rw sandbox, parallel tools, context warning."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import httpx

from btr.config import Config, dumps_config_toml, ensure_home, load_config
from btr.dream import create_dream_provider
from btr.engine import TurnEngine
from btr.events import RunFinishedEvent, TextDeltaEvent, ThoughtDeltaEvent, ToolEndEvent, TurnDoneEvent
from btr.models import resolve_model_spec
from btr.providers.anthropic import AnthropicHttpProvider, build_anthropic_request_body
from btr.providers.base import ProviderError, ProviderTransientError
from btr.providers.openai_compat import (
    OpenAICompatibleHttpProvider,
    build_openai_request_body,
    build_openai_responses_body,
)
from btr.providers.replay import ReplayProvider
from btr.readonly_shell import (
    ReadOnlySandboxUnavailableError,
    WorkspaceSandboxShellExecutor,
    resolve_readonly_sandbox_backend,
)
from btr.registry import create_provider
from btr.runtime import SessionRuntime
from btr.session import SessionStore
from btr.shell import PosixBashExecutor
from btr.types import (
    AssistantItem,
    Attachment,
    HarnessNote,
    ProviderKind,
    ReasoningEffort,
    SandboxMode,
    ToolCall,
    ToolResultItem,
    TurnResult,
    Usage,
    UserItem,
)


def _mock_sse_transport(
    chunks: list[str],
    *,
    captured: list[dict[str, Any]] | None = None,
) -> httpx.MockTransport:
    payload = ("\n".join(chunks) + "\n\n").encode("utf-8")

    def _handler(request: httpx.Request) -> httpx.Response:
        if captured is not None:
            captured.append(
                {
                    "url": str(request.url),
                    "headers": dict(request.headers),
                    "body": json.loads(request.content.decode("utf-8")),
                }
            )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)

    return httpx.MockTransport(_handler)


class TestTicket23DailyDriverGaps(unittest.TestCase):
    """Ticket 23: Anthropic Messages API, OpenAI Responses API, clean meter folding, awake sandbox, parallel tools, high-water context warning."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home = ensure_home(self.root / "home")
        self.workdir = self.root / "repo"
        self.workdir.mkdir()
        self.store = SessionStore(self.home)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_anthropic_provider_streaming_tools_thinking_vision_pdf_and_fork_cache_control(self) -> None:
        # 1. Verify registry + dream provider wiring.
        cfg = Config(
            provider=ProviderKind.ANTHROPIC,
            model="claude-sonnet-4-6",
            reasoning_effort=ReasoningEffort.MEDIUM,
        )
        reg_prov = create_provider("anthropic", home=self.home, config=cfg, shell_name="bash -c")
        dream_prov = create_dream_provider("anthropic", home=self.home, config=cfg, shell_name="bash -c")
        self.assertIsInstance(reg_prov, AnthropicHttpProvider)
        self.assertIsInstance(dream_prov, AnthropicHttpProvider)

        # 2. Verify request body: cache_control on system, tools, fork-prefix message, and last message + image/PDF.
        png_path = self.workdir / "screen.png"
        png_path.write_bytes(b"\x89PNG\r\n\x1a\nfake-png")
        pdf_path = self.workdir / "spec.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\nfake-pdf")

        spec = resolve_model_spec("anthropic", "claude-sonnet-4-6", home=self.home)
        items = [
            UserItem(id="u1", content="Inspect files"),
            AssistantItem(
                id="a1",
                content="Checking",
                tool_calls=(ToolCall(id="toolu_1", name="shell", command="view screen.png", description="view"),),
            ),
            ToolResultItem(
                id="t1",
                call_id="toolu_1",
                command="view screen.png",
                exit_code=0,
                output="viewed",
                attachments=(
                    Attachment(path=str(png_path), mime_type="image/png", size_bytes=16),
                    Attachment(path=str(pdf_path), mime_type="application/pdf", size_bytes=16),
                ),
            ),
            HarnessNote(id="h_fork_child1", content="[btr fork] forked from session p1 -> child1"),
            UserItem(id="u2", content="Continue on branch"),
        ]
        body = build_anthropic_request_body(
            items,
            spec=spec,
            session_header="session_id: p1",
            shell_name="bash -c",
            reasoning_effort="medium",
        )
        self.assertEqual(body["system"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(body["tools"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(body["thinking"]["type"], "enabled")
        self.assertGreater(body["max_tokens"], body["thinking"]["budget_tokens"])

        # Both the tool_result message (pre-fork boundary) and last message must have cache_control!
        tool_msg = body["messages"][2]
        tr_block = tool_msg["content"][0]
        self.assertEqual(tr_block["type"], "tool_result")
        self.assertEqual(tr_block["cache_control"], {"type": "ephemeral"})
        block_types = [b["type"] for b in tr_block["content"]]
        self.assertEqual(block_types, ["text", "image", "document"])

        # 3. Verify live SSE streaming: thinking + signature + text + tool_use + cache usage accounting + echo.
        captured: list[dict[str, Any]] = []
        sse_events = [
            'data: {"type":"message_start","message":{"id":"msg_1","model":"claude-sonnet-4-6","usage":{"input_tokens":50,"cache_read_input_tokens":400,"cache_creation_input_tokens":100,"output_tokens":1}}}',
            "",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
            "",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me check."}}',
            "",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_abc123"}}',
            "",
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
            "",
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Running ls."}}',
            "",
            'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_99","name":"shell","input":{}}}',
            "",
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"command\\":\\"ls\\","}}',
            "",
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\\"description\\":\\"list files\\"}"}}',
            "",
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":42}}',
            "",
            'data: {"type":"message_stop"}',
        ]

        async def _run() -> None:
            prov = AnthropicHttpProvider(
                api_key="sk-ant-test",
                model="claude-sonnet-4-6",
                reasoning_effort="low",
                home=self.home,
                transport=_mock_sse_transport(sse_events, captured=captured),
            )
            try:
                deltas: list[Any] = []
                res: TurnResult | None = None
                async for ev in prov.stream_step([UserItem(id="u1", content="hi")], session_header="session_id: s1"):
                    if isinstance(ev, TurnResult):
                        res = ev
                    else:
                        deltas.append(ev)
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.text, "Running ls.")
                self.assertEqual(res.thoughts, "Let me check.")
                self.assertEqual(len(res.tool_calls), 1)
                self.assertEqual(res.tool_calls[0].id, "toolu_99")
                self.assertEqual(res.tool_calls[0].command, "ls")
                self.assertEqual(res.usage.input_tokens, 550)
                self.assertEqual(res.usage.cached_tokens, 400)
                self.assertEqual(res.usage.output_tokens, 42)
                self.assertTrue(any(isinstance(d, ThoughtDeltaEvent) for d in deltas))
                self.assertTrue(any(isinstance(d, TextDeltaEvent) for d in deltas))
                self.assertTrue(captured[0]["url"].endswith("/v1/messages"))
                self.assertEqual(captured[0]["headers"]["x-api-key"], "sk-ant-test")

                # Thinking block + signature saved and echoed back on the next turn!
                next_body = build_anthropic_request_body(
                    [
                        UserItem(id="u1", content="hi"),
                        AssistantItem(id="a1", content="Running ls.", tool_calls=tuple(res.tool_calls)),
                        ToolResultItem(id="t1", call_id="toolu_99", command="ls", exit_code=0, output="a.py"),
                    ],
                    spec=spec,
                    session_header="session_id: s1",
                    thinking_blocks_by_key=prov._thinking_blocks,
                )
                asst_blocks = next_body["messages"][1]["content"]
                self.assertEqual(asst_blocks[0]["type"], "thinking")
                self.assertEqual(asst_blocks[0]["signature"], "sig_abc123")
            finally:
                await prov.close()

            # Verify Anthropic SSE error frame raises ProviderTransientError.
            err_prov = AnthropicHttpProvider(
                api_key="sk-ant-test",
                model="claude-sonnet-4-6",
                home=self.home,
                transport=_mock_sse_transport(
                    ['data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}']
                ),
            )
            try:
                with self.assertRaises(ProviderTransientError):
                    await err_prov.step([UserItem(id="u1", content="hi")], session_header="session_id: s1")
            finally:
                await err_prov.close()

        asyncio.run(_run())

    def test_openai_responses_api_streaming_tools_reasoning_and_incomplete(self) -> None:
        png_path = self.workdir / "chart.png"
        png_path.write_bytes(b"\x89PNG\r\n\x1a\nchart")
        spec = resolve_model_spec("openai", "gpt-5.2-codex", home=self.home)
        self.assertEqual(spec.api, "openai-responses")

        req_body = build_openai_responses_body(
            [
                UserItem(id="u1", content="Run test"),
                AssistantItem(
                    id="a1",
                    content="Running",
                    tool_calls=(ToolCall(id="call_1", name="shell", command="pytest", description="run tests"),),
                ),
                ToolResultItem(
                    id="t1",
                    call_id="call_1",
                    command="pytest",
                    exit_code=0,
                    output="1 passed",
                    attachments=(Attachment(path=str(png_path), mime_type="image/png", size_bytes=13),),
                ),
            ],
            spec=spec,
            session_header="session_id: resp-s1",
            reasoning_effort="high",
        )
        self.assertEqual(req_body["model"], "gpt-5.2-codex")
        self.assertEqual(req_body["store"], False)
        self.assertEqual(req_body["prompt_cache_key"], "resp-s1")
        self.assertEqual(req_body["reasoning"]["effort"], "high")
        self.assertEqual(req_body["tools"][0]["name"], "shell")
        self.assertTrue(any(it.get("type") == "function_call" for it in req_body["input"]))
        self.assertTrue(any(it.get("type") == "function_call_output" for it in req_body["input"]))
        self.assertTrue(
            any(
                isinstance(it.get("content"), list) and any(p.get("type") == "input_image" for p in it["content"])
                for it in req_body["input"]
            )
        )

        captured: list[dict[str, Any]] = []
        sse_lines = [
            'data: {"type":"response.reasoning_summary_text.delta","delta":"Thinking hard."}',
            "",
            'data: {"type":"response.output_text.delta","delta":"Will run echo."}',
            "",
            'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_item_1","type":"function_call","call_id":"call_resp_1","name":"shell","arguments":""}}',
            "",
            'data: {"type":"response.function_call_arguments.delta","item_id":"fc_item_1","output_index":0,"delta":"{\\"command\\":\\"echo hi\\","}',
            "",
            'data: {"type":"response.function_call_arguments.delta","item_id":"fc_item_1","output_index":0,"delta":"\\"description\\":\\"say hi\\"}"}',
            "",
            'data: {"type":"response.completed","response":{"model":"gpt-5.2-codex","status":"completed","usage":{"input_tokens":300,"input_tokens_details":{"cached_tokens":200},"output_tokens":50,"output_tokens_details":{"reasoning_tokens":20}}}}',
        ]

        async def _run() -> None:
            prov = OpenAICompatibleHttpProvider(
                provider_name="openai",
                model="gpt-5.2-codex",
                api_key="sk-test",
                home=self.home,
                transport=_mock_sse_transport(sse_lines, captured=captured),
            )
            try:
                res = await prov.step([UserItem(id="u1", content="hi")], session_header="session_id: resp-s1")
                self.assertTrue(captured[0]["url"].endswith("/responses"))
                self.assertEqual(res.text, "Will run echo.")
                self.assertEqual(res.thoughts, "Thinking hard.")
                self.assertEqual(len(res.tool_calls), 1)
                self.assertEqual(res.tool_calls[0].id, "call_resp_1")
                self.assertEqual(res.tool_calls[0].command, "echo hi")
                self.assertEqual(res.usage.input_tokens, 300)
                self.assertEqual(res.usage.cached_tokens, 200)
                self.assertEqual(res.usage.thinking_tokens, 20)
            finally:
                await prov.close()

            # Verify incomplete max_output_tokens maps to finish_reason="length" and response.failed raises ProviderError.
            inc_prov = OpenAICompatibleHttpProvider(
                provider_name="openai",
                model="gpt-5.2-codex",
                api_key="sk-test",
                home=self.home,
                transport=_mock_sse_transport(
                    [
                        'data: {"type":"response.output_text.delta","delta":"Partial"}',
                        "",
                        'data: {"type":"response.incomplete","response":{"model":"gpt-5.2-codex","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":10,"output_tokens":5}}}',
                    ]
                ),
            )
            try:
                inc_res = await inc_prov.step([UserItem(id="u1", content="hi")], session_header="session_id: resp-s1")
                self.assertEqual(inc_res.finish_reason, "length")
            finally:
                await inc_prov.close()

            fail_prov = OpenAICompatibleHttpProvider(
                provider_name="openai",
                model="gpt-5.2-codex",
                api_key="sk-test",
                home=self.home,
                transport=_mock_sse_transport(
                    ['data: {"type":"response.failed","response":{"error":{"code":"server_error","message":"boom"}}}']
                ),
            )
            try:
                with self.assertRaises(ProviderError):
                    await fail_prov.step([UserItem(id="u1", content="hi")], session_header="session_id: resp-s1")
            finally:
                await fail_prov.close()

        asyncio.run(_run())

    def test_tool_turn_meter_folds_into_last_tool_result_without_user_role_turn(self) -> None:
        prov = ReplayProvider(
            [
                TurnResult(
                    text="Checking directory",
                    tool_calls=[ToolCall(id="c1", name="shell", command="echo ok_out", description="echo")],
                    usage=Usage(input_tokens=100, output_tokens=20, context_tokens=100),
                ),
                TurnResult(
                    text="All good.",
                    tool_calls=[],
                    usage=Usage(input_tokens=150, output_tokens=10, context_tokens=150),
                ),
            ]
        )

        async def _run() -> None:
            with self.store.create(Config(workdir=str(self.workdir)), title="meter-alt") as sess:
                eng = TurnEngine(session=sess, provider=prov, shell=PosixBashExecutor())
                async for _ in eng.run_turn("Run echo"):
                    pass

                # Turn 2's provider call must see strict [UserItem, AssistantItem(tc), ToolResultItem] with meter INSIDE ToolResultItem.output!
                turn2_items = prov.calls[1].items
                self.assertEqual([type(it) for it in turn2_items], [UserItem, AssistantItem, ToolResultItem])
                assert isinstance(turn2_items[2], ToolResultItem)
                self.assertIn("[btr] turn 1 |", turn2_items[2].output)

                spec = resolve_model_spec("openai", "gpt-5.2", home=self.home)
                oai_body = build_openai_request_body(turn2_items, spec=spec, session_header="session_id: s1")
                roles = [m["role"] for m in oai_body["messages"]]
                self.assertEqual(roles, ["system", "user", "assistant", "tool"])

                # Final non-tool turn still appends a standalone HarnessNote meter.
                self.assertIsInstance(sess.transcript.items[-1], HarnessNote)
                assert isinstance(sess.transcript.items[-1], HarnessNote)
                self.assertIn("[btr] turn 2 |", sess.transcript.items[-1].content)

        asyncio.run(_run())

    def test_opt_in_awake_workspace_rw_sandbox_config_runtime_and_live_seatbelt(self) -> None:
        # 1. Config TOML roundtrip.
        cfg = Config(sandbox=SandboxMode.WORKSPACE_RW, workdir=str(self.workdir))
        cfg_file = self.home / "config.toml"
        cfg_file.write_text(dumps_config_toml(cfg), encoding="utf-8")
        loaded = load_config(self.home)
        self.assertEqual(loaded.sandbox, SandboxMode.WORKSPACE_RW)
        self.assertEqual(Config().sandbox, SandboxMode.NONE)

        # 2. SessionRuntime.pending() with sandbox="workspace-rw" does NOT materialize session_dir on disk!
        if sys.platform == "darwin":
            try:
                resolve_readonly_sandbox_backend("auto")
            except ReadOnlySandboxUnavailableError as exc:
                self.skipTest(str(exc))

            rt = SessionRuntime.pending(
                store=self.store,
                config=Config(sandbox=SandboxMode.WORKSPACE_RW, workdir=str(self.workdir)),
                provider=ReplayProvider([]),
            )
            try:
                self.assertIsInstance(rt.shell, WorkspaceSandboxShellExecutor)
                self.assertFalse((self.home / "sessions" / rt.session_id).exists())
            finally:
                asyncio.run(rt.aclose())

            # 3. Live Seatbelt verification: workdir RW allowed, outside write blocked, credentials read-denied.
            fake_user = self.root / "fake_user"
            fake_home = fake_user / ".btr"
            fake_home.mkdir(parents=True)
            (fake_home / "auth.json").write_text('{"anthropic": "SECRET_TOKEN_XYZ"}', encoding="utf-8")
            (fake_user / ".ssh").mkdir()
            (fake_user / ".ssh" / "id_ed25519").write_text("PRIVATE_KEY_XYZ", encoding="utf-8")
            outside_file = self.root / "outside_blocked.txt"

            async def _run_sbx() -> None:
                with self.store.create(Config(workdir=str(self.workdir)), title="ws-sbx") as sess:
                    sh = WorkspaceSandboxShellExecutor(
                        home=fake_home,
                        session_dir=sess.session_dir,
                        workdir=self.workdir,
                        sandbox="seatbelt",
                        user_home=fake_user,
                    )
                    cmd = (
                        f'echo "ok" > "{self.workdir / "allowed.txt"}"; W_RC=$?; '
                        f'echo "no" > "{outside_file}" 2>/dev/null; O_RC=$?; '
                        f'echo "no" > "{sess.session_dir / "config.toml"}" 2>/dev/null; C_RC=$?; '
                        f'cat "{fake_home / "auth.json"}" 2>/dev/null; A_RC=$?; '
                        f'cat "{fake_user / ".ssh" / "id_ed25519"}" 2>/dev/null; S_RC=$?; '
                        'echo "SBX:$W_RC:$O_RC:$C_RC:$A_RC:$S_RC:ENV=$ANTHROPIC_API_KEY"'
                    )
                    sr = await sh.run(
                        cmd,
                        cwd=self.workdir,
                        timeout_s=15,
                        out_file=sess.out_dir / "ws.txt",
                        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "ANTHROPIC_API_KEY": "LEAKED"},
                    )
                    self.assertIn("SBX:0:1:1:1:1:ENV=", sr.full_text)
                    self.assertNotIn("LEAKED", sr.full_text)
                    self.assertNotIn("SECRET_TOKEN_XYZ", sr.full_text)
                    self.assertTrue((self.workdir / "allowed.txt").is_file())
                    self.assertFalse(outside_file.exists())

            asyncio.run(_run_sbx())

    @unittest.skipIf(os.name == "nt", "POSIX parallel shell test")
    def test_parallel_multi_tool_execution_deterministic_order_and_isolated_attachments(self) -> None:
        p1 = self.workdir / "img1.png"
        p2 = self.workdir / "img2.png"
        p3 = self.workdir / "img3.png"
        for p in (p1, p2, p3):
            p.write_bytes(b"\x89PNG\r\n\x1a\nimg")

        def _cmd(label: str, img: Path, delay: float) -> str:
            rec = json.dumps({"path": str(img), "mime_type": "image/png", "size_bytes": 11})
            return f"sleep {delay} && printf '%s\\n' '{rec}' >> \"$BTR_ATTACHMENTS_FILE\" && echo {label}"

        prov = ReplayProvider(
            [
                TurnResult(
                    text="Running 3 parallel checks.",
                    tool_calls=[
                        ToolCall(id="c1", name="shell", command=_cmd("FIRST", p1, 0.35), description="first"),
                        ToolCall(id="c2", name="shell", command=_cmd("SECOND", p2, 0.25), description="second"),
                        ToolCall(id="c3", name="shell", command=_cmd("THIRD", p3, 0.15), description="third"),
                    ],
                    usage=Usage(input_tokens=50, output_tokens=30),
                ),
                TurnResult(text="All 3 done.", tool_calls=[], usage=Usage(input_tokens=100, output_tokens=10)),
            ]
        )

        async def _run() -> None:
            with self.store.create(Config(workdir=str(self.workdir)), title="parallel-tools") as sess:
                eng = TurnEngine(session=sess, provider=prov, shell=PosixBashExecutor())
                end_events: list[ToolEndEvent] = []
                t0 = time.monotonic()
                async for ev in eng.run_turn("Run 3 parallel checks"):
                    if isinstance(ev, ToolEndEvent):
                        end_events.append(ev)
                elapsed = time.monotonic() - t0

                # 0.35 + 0.25 + 0.15 = 0.75s serial; parallel finishes in ~0.35-0.55s!
                self.assertLess(elapsed, 0.68, f"expected parallel execution < 0.68s, took {elapsed:.2f}s")
                self.assertEqual([e.call.id for e in end_events], ["c1", "c2", "c3"])

                trs = [it for it in sess.transcript.items if isinstance(it, ToolResultItem)]
                self.assertEqual([tr.call_id for tr in trs], ["c1", "c2", "c3"])
                self.assertIn("FIRST", trs[0].output)
                self.assertIn("SECOND", trs[1].output)
                self.assertIn("THIRD", trs[2].output)
                # Each call must have strictly its own isolated attachment!
                self.assertEqual([Path(a.path) for a in trs[0].attachments], [p1.resolve()])
                self.assertEqual([Path(a.path) for a in trs[1].attachments], [p2.resolve()])
                self.assertEqual([Path(a.path) for a in trs[2].attachments], [p3.resolve()])

        asyncio.run(_run())

    def test_high_water_context_utilization_warning(self) -> None:
        class _WindowedProvider(ReplayProvider):
            context_window = 100_000

        prov = _WindowedProvider(
            [
                TurnResult(
                    text="Done.",
                    tool_calls=[],
                    usage=Usage(input_tokens=85_000, context_tokens=85_000, output_tokens=200),
                )
            ]
        )

        async def _run() -> None:
            with self.store.create(Config(workdir=str(self.workdir)), title="ctx-warn") as sess:
                eng = TurnEngine(session=sess, provider=prov, shell=PosixBashExecutor())
                done_ev: TurnDoneEvent | None = None
                fin_ev: RunFinishedEvent | None = None
                async for ev in eng.run_turn("Big context"):
                    if isinstance(ev, TurnDoneEvent):
                        done_ev = ev
                    elif isinstance(ev, RunFinishedEvent):
                        fin_ev = ev
                self.assertIsNotNone(done_ev)
                self.assertIsNotNone(fin_ev)
                assert done_ev is not None
                self.assertIn("85.0%", done_ev.meter)
                self.assertIn("ctx prune", done_ev.meter)
                notes = [it.content for it in sess.transcript.items if isinstance(it, HarnessNote)]
                self.assertTrue(any("85.0%" in n and "ctx prune" in n for n in notes))

        asyncio.run(_run())

    def test_deepseek_thinking_folds_midturn_fork_into_tool_result(self) -> None:
        items = [
            UserItem(id="u0", content="Read spec and fanout."),
            AssistantItem(id="a1", content="Reading.", tool_calls=(ToolCall(id="c1", name="shell", command="cat spec"),)),
            ToolResultItem(id="t1", call_id="c1", command="cat spec", exit_code=0, output="big spec\n[btr] turn 1"),
            AssistantItem(id="a2", content="Fanning.", tool_calls=(ToolCall(id="c2", name="shell", command="btr fanout"),)),
            ToolResultItem(id="t2", call_id="c2", command="btr fanout", exit_code=0, output="[btr: forked child branch during in-flight parent tool call]"),
            HarnessNote(id="h_fork_child1", content="[btr] forked from session p1"),
            UserItem(id="u1", content="Strategy 1: solve with DP"),
        ]
        ds_spec = resolve_model_spec("deepseek", "deepseek-flash", home=self.home)
        ds_body = build_openai_request_body(items, spec=ds_spec, session_header="session_id: p1", reasoning_effort="low")
        self.assertEqual([m["role"] for m in ds_body["messages"]], ["system", "user", "assistant", "tool", "assistant", "tool"])
        folded_tool = json.loads(ds_body["messages"][-1]["content"])
        self.assertIn("[btr] forked from session p1", folded_tool["output"])
        self.assertIn("Strategy 1: solve with DP", folded_tool["output"])

        # OpenAI (non-DeepSeek) preserves explicit user boundary + prompt messages unchanged.
        oai_spec = resolve_model_spec("openai", "gpt-5.4", home=self.home)
        oai_body = build_openai_request_body(items, spec=oai_spec, session_header="session_id: p1", reasoning_effort="low")
        self.assertEqual([m["role"] for m in oai_body["messages"]], ["system", "user", "assistant", "tool", "assistant", "tool", "user", "user"])


if __name__ == "__main__":
    unittest.main()
