"""Unit tests for Ticket 12: GeminiHttpProvider, SSE streaming, HTTP error mapping, and `view <image>` CLI."""
from __future__ import annotations

import asyncio
import base64
import builtins
import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

from btr.cli import _run_repl
from btr.cli import main as cli_main
from btr.config import Config, ensure_home
from btr.engine import TurnEngine
from btr.events import (
    HarnessEvent,
    RunFinishedEvent,
    TextDeltaEvent,
    ThoughtDeltaEvent,
)
from btr.protocols import Provider as ProviderProtocol
from btr.protocols import StreamingProvider as StreamingProviderProtocol
from btr.providers.base import ProviderError, ProviderRequestError, ProviderTransientError
from btr.providers.gemini import GeminiHttpProvider, classify_http_status
from btr.registry import PROVIDER_REGISTRY, create_provider, create_shell
from btr.runtime import SessionRuntime
from btr.session import SessionStore
from btr.toolbox import discover_tools, ensure_builtin_shims, show_tool
from btr.types import ProviderKind, ToolResultItem
from btr.view import inspect_media_file
from btr.view import main as view_main


def _sse_body(chunks: list[dict[str, Any]]) -> bytes:
    parts = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    return "".join(parts).encode("utf-8")


def _minimal_png_bytes(width: int = 12, height: int = 8) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"


def _minimal_gif_bytes(width: int = 32, height: int = 16) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\x00\x00\x00"


class TestGeminiHttpProviderAndVision(unittest.TestCase):
    def test_protocol_registry_and_missing_httpx_or_api_key(self) -> None:
        self.assertIn("gemini", PROVIDER_REGISTRY)
        with tempfile.TemporaryDirectory() as tmp:
            prov = create_provider("gemini", home=Path(tmp), config=Config(model="gemini-2.5-pro"), shell_name="bash -c")
            self.assertIsInstance(prov, GeminiHttpProvider)
            assert isinstance(prov, GeminiHttpProvider)
            self.assertIsInstance(prov, ProviderProtocol)
            self.assertIsInstance(prov, StreamingProviderProtocol)
            self.assertTrue(prov.supports_vision)

        # Missing API key raises ProviderRequestError cleanly.
        prov_no_key = GeminiHttpProvider(api_key="", model="gemini-2.5-flash")
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            self.assertRaises(ProviderRequestError) as cm_key,
        ):
            asyncio.run(prov_no_key.step([{"role": "user", "content": "hi"}], session_header="[SESSION CONTEXT]"))
        self.assertIn("GEMINI_API_KEY", str(cm_key.exception))

        # Missing httpx raises ProviderError with install instructions.
        real_import = builtins.__import__

        def _block_httpx(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "httpx":
                raise ImportError("No module named 'httpx'")
            return real_import(name, *args, **kwargs)

        with (
            mock.patch("builtins.__import__", side_effect=_block_httpx),
            self.assertRaises(ProviderError) as cm_imp,
        ):
            asyncio.run(
                GeminiHttpProvider(api_key="test-key").step(
                    [{"role": "user", "content": "hi"}], session_header="[SESSION CONTEXT]"
                )
            )
        self.assertIn("btr[http]", str(cm_imp.exception))

    def test_direct_http_status_classification(self) -> None:
        for code in (408, 429, 500, 502, 503, 504, 529):
            self.assertIsInstance(classify_http_status(code, "upstream issue"), ProviderTransientError)
        for code in (400, 401, 403, 404, 413, 422):
            self.assertIsInstance(classify_http_status(code, "bad request"), ProviderRequestError)

    def test_sse_streaming_native_tool_call_retry_and_vision_attachment_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            work = root / "work"
            work.mkdir()
            img_path = work / "chart.png"
            png_bytes = _minimal_png_bytes(64, 48)
            img_path.write_bytes(png_bytes)

            seen_requests: list[dict[str, Any]] = []
            call_num = {"n": 0}

            def _handler(request: httpx.Request) -> httpx.Response:
                call_num["n"] += 1
                body = json.loads(request.content.decode("utf-8"))
                seen_requests.append(body)
                self.assertEqual(request.headers.get("x-goog-api-key"), "fake-gemini-key")
                self.assertEqual(request.url.params.get("alt"), "sse")

                # Call 1: transient 503 -> TurnEngine retries transparently!
                if call_num["n"] == 1:
                    return httpx.Response(
                        503,
                        json={"error": {"status": "UNAVAILABLE", "message": "Service overloaded"}},
                    )

                # Call 2: stream thoughts + native `shell` functionCall invoking `view chart.png`
                if call_num["n"] == 2:
                    chunks = [
                        {
                            "modelVersion": "gemini-2.5-pro",
                            "candidates": [
                                {"content": {"role": "model", "parts": [{"text": "Let me inspect ", "thought": True}]}}
                            ],
                        },
                        {
                            "modelVersion": "gemini-2.5-pro",
                            "candidates": [
                                {"content": {"role": "model", "parts": [{"text": "the chart.", "thought": True}]}}
                            ],
                        },
                        {
                            "modelVersion": "gemini-2.5-pro",
                            "candidates": [
                                {
                                    "content": {
                                        "role": "model",
                                        "parts": [
                                            {
                                                "thoughtSignature": "sig-turn-1",
                                                "functionCall": {
                                                    "id": "fc_view_1",
                                                    "name": "shell",
                                                    "args": {
                                                        "command": "view chart.png",
                                                        "description": "Attach chart.png for inspection",
                                                    },
                                                },
                                            }
                                        ],
                                    }
                                }
                            ],
                            "usageMetadata": {
                                "promptTokenCount": 500,
                                "cachedContentTokenCount": 200,
                                "candidatesTokenCount": 30,
                                "thoughtsTokenCount": 15,
                            },
                        },
                    ]
                    return httpx.Response(200, content=_sse_body(chunks), headers={"content-type": "text/event-stream"})

                # Call 3: stream final text answer after inspecting inlineData image!
                chunks = [
                    {
                        "modelVersion": "gemini-2.5-pro",
                        "candidates": [{"content": {"role": "model", "parts": [{"text": "The chart is "}]}}],
                    },
                    {
                        "modelVersion": "gemini-2.5-pro",
                        "candidates": [{"content": {"role": "model", "parts": [{"text": "64x48 PNG!"}]}}],
                        "usageMetadata": {
                            "promptTokenCount": 900,
                            "cachedContentTokenCount": 400,
                            "candidatesTokenCount": 20,
                            "thoughtsTokenCount": 5,
                        },
                    },
                ]
                return httpx.Response(200, content=_sse_body(chunks), headers={"content-type": "text/event-stream"})

            provider = GeminiHttpProvider(
                api_key="fake-gemini-key",
                model="gemini-2.5-pro",
                transport=httpx.MockTransport(_handler),
            )
            store = SessionStore(home)
            events: list[HarnessEvent] = []

            async def _run() -> tuple[RunFinishedEvent, list[ToolResultItem]]:
                try:
                    with store.create(Config(workdir=str(work), provider=ProviderKind.GEMINI)) as session:
                        engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                        fin: RunFinishedEvent | None = None
                        async for ev in engine.run_turn("Inspect chart.png"):
                            events.append(ev)
                            if isinstance(ev, RunFinishedEvent):
                                fin = ev
                        assert fin is not None
                        tools = [it for it in session.transcript.items if isinstance(it, ToolResultItem)]
                        return fin, tools
                finally:
                    await provider.close()

            fin, tool_items = asyncio.run(_run())
            self.assertEqual(fin.status, "done")
            self.assertEqual(fin.response, "The chart is 64x48 PNG!")
            self.assertEqual(call_num["n"], 3)

            # Verify live incremental thought & text deltas were yielded!
            thought_deltas = [e.text for e in events if isinstance(e, ThoughtDeltaEvent)]
            text_deltas = [e.text for e in events if isinstance(e, TextDeltaEvent)]
            self.assertEqual(thought_deltas, ["Let me inspect ", "the chart."])
            self.assertEqual(text_deltas, ["The chart is ", "64x48 PNG!"])

            # Verify `view chart.png` attached the PNG onto ToolResultItem and Gemini received inlineData + thoughtSignature!
            self.assertEqual(len(tool_items), 1)
            self.assertEqual(len(tool_items[0].attachments), 1)
            self.assertEqual(tool_items[0].attachments[0].mime_type, "image/png")
            self.assertEqual(tool_items[0].attachments[0].width, 64)
            self.assertEqual(tool_items[0].attachments[0].height, 48)

            turn2_contents = seen_requests[2]["contents"]
            model_parts = [p for c in turn2_contents if c["role"] == "model" for p in c["parts"]]
            self.assertTrue(any(p.get("thoughtSignature") == "sig-turn-1" for p in model_parts))
            user_parts = [p for c in turn2_contents if c["role"] == "user" for p in c["parts"]]
            inline_parts = [p["inlineData"] for p in user_parts if "inlineData" in p]
            self.assertEqual(len(inline_parts), 1)
            self.assertEqual(inline_parts[0]["mimeType"], "image/png")
            self.assertEqual(base64.b64decode(inline_parts[0]["data"]), png_bytes)

    def test_repl_streaming_renders_once_without_duplicate_final_print(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            work = root / "work"
            work.mkdir()

            def _handler(request: httpx.Request) -> httpx.Response:
                chunks = [
                    {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello ", "thought": True}]}}]},
                    {"candidates": [{"content": {"role": "model", "parts": [{"text": "streamed "}]}}]},
                    {
                        "candidates": [{"content": {"role": "model", "parts": [{"text": "world!"}]}}],
                        "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 10},
                    },
                ]
                return httpx.Response(200, content=_sse_body(chunks), headers={"content-type": "text/event-stream"})

            provider = GeminiHttpProvider(
                api_key="fake-key",
                model="gemini-2.5-flash",
                transport=httpx.MockTransport(_handler),
            )
            store = SessionStore(home)
            rt = SessionRuntime.pending(store=store, config=Config(workdir=str(work)), provider=provider)
            inputs = iter(["Say hello", "/quit"])
            out = io.StringIO()
            err = io.StringIO()
            with (
                mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)),
                mock.patch("btr.cli._setup_readline"),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                rc = _run_repl(rt)
            self.assertEqual(rc, 0)
            # Final answer appears ONCE (streamed), not printed twice!
            self.assertEqual(out.getvalue().count("streamed world!"), 1)
            self.assertIn("Hello", err.getvalue())

    def test_view_cli_formats_limits_degradation_and_packaging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            png = root / "pic.png"
            gif = root / "anim.gif"
            pdf = root / "doc.pdf"
            bad = root / "notes.txt"
            png.write_bytes(_minimal_png_bytes(100, 50))
            gif.write_bytes(_minimal_gif_bytes(32, 16))
            pdf.write_bytes(b"%PDF-1.7\n%demo\n")
            bad.write_text("just plain text", encoding="utf-8")

            att_png = inspect_media_file(png)
            self.assertEqual((att_png.mime_type, att_png.width, att_png.height), ("image/png", 100, 50))
            att_gif = inspect_media_file(gif)
            self.assertEqual((att_gif.mime_type, att_gif.width, att_gif.height), ("image/gif", 32, 16))
            att_pdf = inspect_media_file(pdf)
            self.assertEqual((att_pdf.mime_type, att_pdf.width, att_pdf.height), ("application/pdf", None, None))
            with self.assertRaises(ValueError):
                inspect_media_file(bad)

            # Text-only degradation note when BTR_PROVIDER_MULTIMODAL=0.
            queue_file = root / "pending.jsonl"
            out = io.StringIO()
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "BTR_ATTACHMENTS_FILE": str(queue_file),
                        "BTR_PROVIDER_MULTIMODAL": "0",
                        "BTR_PROVIDER_NAME": "agy",
                    },
                ),
                contextlib.redirect_stdout(out),
            ):
                rc = view_main([str(png)])
            self.assertEqual(rc, 0)
            self.assertIn("100x50", out.getvalue())
            self.assertIn("text-only", out.getvalue())
            self.assertTrue(queue_file.is_file())

            # Packaged in toolbox + shims + `btr view` CLI subcommand!
            shims = ensure_builtin_shims(home=home)
            self.assertIn("view", shims)
            self.assertIn("view", {t.name for t in discover_tools(home=home)})
            entry = show_tool("view", home=home)
            assert entry is not None
            self.assertIn("view <path>", entry.body)

            out_cli = io.StringIO()
            with contextlib.redirect_stdout(out_cli):
                self.assertEqual(cli_main(["view", str(pdf), "--json"]), 0)
            parsed = json.loads(out_cli.getvalue())
            self.assertEqual(parsed["attachments"][0]["mime_type"], "application/pdf")

            # Verify `import btr` stays zero-dependency (does NOT eagerly import httpx)!
            proc = subprocess.run(
                [sys.executable, "-c", "import sys, btr, btr.cli; assert 'httpx' not in sys.modules, 'httpx eagerly imported!'"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)

    def test_headless_json_mode_with_streaming_gemini_and_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            work = root / "work"
            work.mkdir()

            def _handler(request: httpx.Request) -> httpx.Response:
                chunks = [
                    {"candidates": [{"content": {"role": "model", "parts": [{"text": "Alpha "}]}}]},
                    {
                        "candidates": [{"content": {"role": "model", "parts": [{"text": "Beta"}]}}],
                        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 8},
                    },
                ]
                return httpx.Response(200, content=_sse_body(chunks), headers={"content-type": "text/event-stream"})

            reg_name = "test-gemini-json"

            def _factory(*, home: Path, config: Config, shell_name: str) -> GeminiHttpProvider:
                return GeminiHttpProvider(
                    api_key="fake",
                    model="gemini-2.5-flash",
                    shell_name=shell_name,
                    transport=httpx.MockTransport(_handler),
                )

            from btr.registry import register_provider

            register_provider(reg_name, _factory)
            try:
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    rc = cli_main(
                        [
                            "--home",
                            str(home),
                            "--workdir",
                            str(work),
                            "--provider",
                            reg_name,
                            "-p",
                            "Say alpha beta",
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 0)
                envelope = json.loads(out.getvalue())
                self.assertEqual(envelope["status"], "done")
                self.assertEqual(envelope["response"], "Alpha Beta")
                self.assertEqual(envelope["usage"]["input_tokens"], 40)
                self.assertEqual(envelope["usage"]["output_tokens"], 8)
            finally:
                PROVIDER_REGISTRY.pop(reg_name, None)

            # Verify cancellation raises CancelledError cleanly and closes provider.
            class _SlowStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield b'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]}}]}\n\n'
                    await asyncio.sleep(60)

                async def aclose(self) -> None:
                    pass

            def _slow_handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, stream=_SlowStream(), headers={"content-type": "text/event-stream"})

            slow_prov = GeminiHttpProvider(api_key="fake", transport=httpx.MockTransport(_slow_handler))

            async def _cancel_test() -> None:
                task = asyncio.create_task(
                    slow_prov.step([{"role": "user", "content": "wait"}], session_header="[SESSION CONTEXT]")
                )
                await asyncio.sleep(0.05)
                slow_prov.cancel()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                await slow_prov.close()

            asyncio.run(_cancel_test())


if __name__ == "__main__":
    unittest.main()
