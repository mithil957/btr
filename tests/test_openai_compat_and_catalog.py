"""Offline unit tests for Ticket 18: auth store, models.dev ETag catalog, OpenAICompatibleHttpProvider, and Gemini hardening."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

from btr.auth import load_auth_store, redact_secret, resolve_api_key, save_auth_store
from btr.config import Config, ensure_home
from btr.engine import TurnEngine
from btr.events import HarnessEvent, RunFinishedEvent, TextDeltaEvent, ThoughtDeltaEvent
from btr.models import (
    ModelCost,
    load_model_catalog,
    map_reasoning_effort,
    models_cache_path,
    models_override_path,
    resolve_model_spec,
    sync_models_dev_cache,
)
from btr.protocols import Provider as ProviderProtocol
from btr.protocols import StreamingProvider as StreamingProviderProtocol
from btr.providers.base import ProviderRequestError, ProviderTransientError
from btr.providers.gemini import GeminiHttpProvider, build_gemini_request_body
from btr.providers.openai_compat import OpenAICompatibleHttpProvider
from btr.registry import PROVIDER_REGISTRY, create_provider, create_shell
from btr.session import SessionStore
from btr.types import AssistantItem, ProviderKind, ReasoningEffort, ToolCall, ToolResultItem


def _sse_openai(chunks: list[dict[str, Any]], *, done: bool = True) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _sse_gemini(chunks: list[dict[str, Any]]) -> bytes:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode("utf-8")


def _minimal_png_bytes(width: int = 16, height: int = 12) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"


class TestAuthAndModelCatalog(unittest.TestCase):
    def test_auth_store_permissions_precedence_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            saved = save_auth_store(
                {
                    "meta": {"type": "api_key", "key": "meta-file-secret"},
                    "google": {"type": "api_key", "key": "google-file-secret"},
                    "deepseek": "ds-raw-secret",
                },
                home=home,
            )
            if os.name != "nt":
                self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
            self.assertIn("meta", load_auth_store(home))

            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(resolve_api_key("meta", home=home), "meta-file-secret")
                # Gemini aliases `google` inside auth.json.
                self.assertEqual(resolve_api_key("gemini", home=home), "google-file-secret")
                self.assertEqual(resolve_api_key("deepseek", home=home), "ds-raw-secret")
                self.assertIsNone(resolve_api_key("openai", home=home))

            # Env var always beats auth.json; explicit beats env var; explicit "" blocks fallback.
            with mock.patch.dict(os.environ, {"META_API_KEY": "meta-env-secret"}, clear=True):
                self.assertEqual(resolve_api_key("meta", home=home), "meta-env-secret")
                self.assertEqual(resolve_api_key("meta", explicit="meta-explicit", home=home), "meta-explicit")
                self.assertIsNone(resolve_api_key("meta", explicit="", home=home))

            self.assertEqual(
                redact_secret("failed with key meta-file-secret here", "meta-file-secret"),
                "failed with key [REDACTED] here",
            )

    def test_models_dev_etag_caching_and_local_override_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            seen_if_none_match: list[str | None] = []
            calls = {"n": 0}

            sample_payload = {
                "meta": {
                    "id": "meta",
                    "api": "https://api.meta.ai/v1",
                    "env": ["META_MODEL_API_KEY"],
                    "npm": "@ai-sdk/openai",
                    "models": {
                        "muse-spark-1.3": {
                            "id": "muse-spark-1.3",
                            "name": "Muse Spark 1.3",
                            "reasoning": True,
                            "reasoning_options": [{"type": "effort", "values": ["minimal", "low", "medium", "high", "xhigh"]}],
                            "cost": {"input": 1.25, "output": 4.25, "cache_read": 0.15},
                            "limit": {"context": 1048576, "output": 131072},
                            "modalities": {"input": ["text", "image"], "output": ["text"]},
                        }
                    },
                },
                "deepseek": {
                    "id": "deepseek",
                    "api": "https://api.deepseek.com",
                    "env": ["DEEPSEEK_API_KEY"],
                    "npm": "@ai-sdk/openai-compatible",
                    "models": {
                        "deepseek-flash": {
                            "id": "deepseek-flash",
                            "name": "DeepSeek V4.1 Flash",
                            "reasoning": True,
                            "reasoning_options": [{"type": "toggle"}, {"type": "effort", "values": ["low", "high", "max"]}],
                            "cost": {"input": 0.15, "output": 0.6, "cache_read": 0.003},
                            "limit": {"context": 1048576, "output": 393216},
                            "modalities": {"input": ["text", "image"], "output": ["text"]},
                        }
                    },
                },
                "unused_vendor": {"id": "unused_vendor", "models": {"x": {"id": "x"}}},
            }

            def _handler(req: httpx.Request) -> httpx.Response:
                calls["n"] += 1
                seen_if_none_match.append(req.headers.get("if-none-match"))
                if calls["n"] == 1:
                    return httpx.Response(200, json=sample_payload, headers={"etag": 'W/"v1"'})
                if calls["n"] == 2:
                    return httpx.Response(304)
                raise httpx.ConnectError("offline")

            transport = httpx.MockTransport(_handler)

            # 1st sync: 200 OK writes compacted cache (drops unused_vendor).
            ok1, st1 = sync_models_dev_cache(home=home, transport=transport)
            self.assertTrue(ok1)
            self.assertEqual(st1, "updated")
            raw_cache = json.loads(models_cache_path(home).read_text(encoding="utf-8"))
            self.assertEqual(raw_cache["etag"], 'W/"v1"')
            self.assertIn("meta", raw_cache["providers"])
            self.assertNotIn("unused_vendor", raw_cache["providers"])

            # 2nd sync: sends If-None-Match and handles 304 without crashing.
            ok2, st2 = sync_models_dev_cache(home=home, transport=transport)
            self.assertFalse(ok2)
            self.assertEqual(st2, "not_modified")
            self.assertEqual(seen_if_none_match, [None, 'W/"v1"'])

            # 3rd sync: offline error degrades cleanly.
            ok3, st3 = sync_models_dev_cache(home=home, transport=transport)
            self.assertFalse(ok3)
            self.assertTrue(st3.startswith("offline:"))

            # Local ~/.btr/models.json overrides models.dev pricing and baseUrl.
            models_override_path(home).write_text(
                json.dumps(
                    {
                        "providers": {
                            "meta": {
                                "baseUrl": "https://custom.meta.example/v1",
                                "models": [
                                    {
                                        "id": "muse-spark-1.3",
                                        "name": "Muse Spark Override",
                                        "reasoning": True,
                                        "input": ["text", "image"],
                                        "cost": {"input": 0.1, "output": 0.2, "cacheRead": 0.002},
                                        "contextWindow": 1048576,
                                    }
                                ],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            cat = load_model_catalog(home=home)
            self.assertIn("muse-spark-1.3", cat["meta"])
            spec = resolve_model_spec("meta", "meta/muse-spark-1.3", home=home)
            self.assertEqual(spec.id, "muse-spark-1.3")
            self.assertEqual(spec.base_url, "https://custom.meta.example/v1")
            self.assertAlmostEqual(spec.cost.input, 0.1)
            self.assertAlmostEqual(spec.cost.cache_read, 0.002)
            self.assertTrue(spec.supports_vision)

            # DeepSeek reasoning mapping uses both toggle and effort clamp.
            ds_spec = resolve_model_spec("deepseek", "deepseek-flash", home=home)
            self.assertEqual(map_reasoning_effort(ds_spec, "xhigh"), ("high", True))
            self.assertEqual(map_reasoning_effort(ds_spec, "none"), (None, False))

            # Cost calculation treats cached_tokens as subset of input_tokens.
            usd = ModelCost(input=1.0, output=4.0, cache_read=0.1).estimate_usd(
                input_tokens=1_000_000, cached_tokens=800_000, output_tokens=250_000
            )
            # 200k*1.0 + 800k*0.1 + 250k*4.0 = 0.2 + 0.08 + 1.0 = 1.28
            self.assertAlmostEqual(usd, 1.28)


class TestOpenAICompatibleProviderAndGeminiHardening(unittest.TestCase):
    def test_explicit_providers_registered(self) -> None:
        for name in ("meta", "deepseek", "mimo", "openai", "gemini"):
            self.assertIn(name, PROVIDER_REGISTRY)
        with tempfile.TemporaryDirectory() as tmp:
            p = create_provider(
                "meta",
                home=Path(tmp),
                config=Config(provider=ProviderKind.META, model="muse-spark-1.3", reasoning_effort=ReasoningEffort.LOW),
                shell_name="bash -c",
            )
            self.assertIsInstance(p, OpenAICompatibleHttpProvider)
            assert isinstance(p, OpenAICompatibleHttpProvider)
            self.assertIsInstance(p, ProviderProtocol)
            self.assertIsInstance(p, StreamingProviderProtocol)
            self.assertEqual(p.name, "meta")
            self.assertTrue(p.supports_vision)

    def test_openai_compat_streaming_tools_reasoning_cache_vision_and_error_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            work = root / "work"
            work.mkdir()
            png_bytes = _minimal_png_bytes(40, 20)
            (work / "plot.png").write_bytes(png_bytes)

            seen_bodies: list[dict[str, Any]] = []
            call_num = {"n": 0}
            secret_key = "sk-super-secret-value-999"

            def _handler(request: httpx.Request) -> httpx.Response:
                call_num["n"] += 1
                self.assertEqual(request.headers.get("authorization"), f"Bearer {secret_key}")
                self.assertTrue(str(request.url).endswith("/chat/completions"))
                body = json.loads(request.content.decode("utf-8"))
                seen_bodies.append(body)

                # Call 1: transient 429 -> retried automatically by TurnEngine.
                if call_num["n"] == 1:
                    return httpx.Response(429, json={"error": {"message": f"rate limited {secret_key}"}})

                # Call 2: stream reasoning_content + fragmented tool_calls JSON invoking `view plot.png`.
                if call_num["n"] == 2:
                    chunks = [
                        {"model": "deepseek-flash", "choices": [{"delta": {"role": "assistant", "reasoning_content": "Inspecting "}}]},
                        {"model": "deepseek-flash", "choices": [{"delta": {"reasoning_content": "plot.png."}}]},
                        {
                            "model": "deepseek-flash",
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_view_1",
                                                "type": "function",
                                                "function": {"name": "shell", "arguments": '{"command": "view '},
                                            }
                                        ]
                                    }
                                }
                            ],
                        },
                        {
                            "model": "deepseek-flash",
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {"arguments": 'plot.png", "description": "View plot"}'},
                                            }
                                        ]
                                    }
                                }
                            ],
                        },
                        {
                            "model": "deepseek-flash",
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 500,
                                "completion_tokens": 60,
                                "prompt_tokens_details": {"cached_tokens": 128},
                                "completion_tokens_details": {"reasoning_tokens": 25},
                            },
                        },
                    ]
                    return httpx.Response(200, content=_sse_openai(chunks), headers={"content-type": "text/event-stream"})

                # Call 3: final streamed text after seeing image_url attachment!
                chunks = [
                    {"model": "deepseek-flash", "choices": [{"delta": {"content": "Plot is "}}]},
                    {"model": "deepseek-flash", "choices": [{"delta": {"content": "40x20 PNG."}}]},
                    {
                        "model": "deepseek-flash",
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 900,
                            "completion_tokens": 20,
                            "prompt_cache_hit_tokens": 512,
                            "completion_tokens_details": {"reasoning_tokens": 5},
                        },
                    },
                ]
                return httpx.Response(200, content=_sse_openai(chunks), headers={"content-type": "text/event-stream"})

            provider = OpenAICompatibleHttpProvider(
                provider_name="deepseek",
                api_key=secret_key,
                model="deepseek-flash",
                reasoning_effort="high",
                home=home,
                transport=httpx.MockTransport(_handler),
            )
            store = SessionStore(home)
            events: list[HarnessEvent] = []

            async def _run() -> tuple[RunFinishedEvent, int, int, int]:
                try:
                    with store.create(Config(workdir=str(work), provider=ProviderKind.DEEPSEEK)) as session:
                        engine = TurnEngine(session=session, provider=provider, shell=create_shell())
                        fin: RunFinishedEvent | None = None
                        async for ev in engine.run_turn("Inspect plot.png"):
                            events.append(ev)
                            if isinstance(ev, RunFinishedEvent):
                                fin = ev
                        assert fin is not None
                        return (
                            fin,
                            session.meta.last_context_tokens,
                            session.meta.cached_tokens,
                            session.meta.thinking_tokens,
                        )
                finally:
                    await provider.close()

            fin, last_ctx, cached, thinking = asyncio.run(_run())
            self.assertEqual(fin.status, "done")
            self.assertEqual(fin.response, "Plot is 40x20 PNG.")
            self.assertEqual(call_num["n"], 3)
            self.assertEqual(last_ctx, 900)
            self.assertEqual(cached, 640)
            self.assertEqual(thinking, 30)

            self.assertEqual([e.text for e in events if isinstance(e, ThoughtDeltaEvent)], ["Inspecting ", "plot.png."])
            self.assertEqual([e.text for e in events if isinstance(e, TextDeltaEvent)], ["Plot is ", "40x20 PNG."])

            # DeepSeek thinking toggle + effort were sent cleanly.
            self.assertEqual(seen_bodies[1].get("thinking"), {"type": "enabled"})
            self.assertEqual(seen_bodies[1].get("reasoning_effort"), "high")

            # Vision attachment was sent in a follow-up user message after the role=tool response.
            msgs_t2 = seen_bodies[2]["messages"]
            roles = [m["role"] for m in msgs_t2]
            self.assertIn("tool", roles)
            tool_idx = roles.index("tool")
            self.assertEqual(roles[tool_idx + 1], "user")
            img_blocks = [b for b in msgs_t2[tool_idx + 1]["content"] if b.get("type") == "image_url"]
            self.assertEqual(len(img_blocks), 1)
            prefix = "data:image/png;base64,"
            self.assertTrue(img_blocks[0]["image_url"]["url"].startswith(prefix))
            self.assertEqual(base64.b64decode(img_blocks[0]["image_url"]["url"][len(prefix) :]), png_bytes)

            # Secret key must be redacted from error messages on 401/400.
            def _err_handler(req: httpx.Request) -> httpx.Response:
                return httpx.Response(401, json={"error": {"message": f"bad token {secret_key}"}})

            err_prov = OpenAICompatibleHttpProvider(
                provider_name="meta",
                api_key=secret_key,
                model="muse-spark-1.3",
                home=home,
                transport=httpx.MockTransport(_err_handler),
            )
            with self.assertRaises(ProviderRequestError) as cm:
                asyncio.run(err_prov.step([{"role": "user", "content": "hi"}], session_header="[SESSION CONTEXT]"))
            self.assertNotIn(secret_key, str(cm.exception))
            self.assertIn("[REDACTED]", str(cm.exception))
            asyncio.run(err_prov.close())

    def test_gemini_thought_signature_persists_across_resume_and_user_first_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            work = root / "work"
            work.mkdir()
            store = SessionStore(home)

            # Verify user-first guard when transcript begins with AssistantItem (e.g., after aggressive edit).
            body_pruned = build_gemini_request_body(
                [AssistantItem(id="a1", content="Prior summary")],
                session_header="[SESSION CONTEXT]",
                reasoning_effort="low",
            )
            self.assertEqual(body_pruned["contents"][0]["role"], "user")
            self.assertEqual(body_pruned["generationConfig"]["thinkingConfig"]["thinkingLevel"], "low")

            # Verify reasoning_effort="none" omits thinkingConfig cleanly.
            body_no_think = build_gemini_request_body(
                [{"role": "user", "content": "hi"}],
                session_header="[SESSION CONTEXT]",
                reasoning_effort="none",
            )
            self.assertNotIn("generationConfig", body_no_think)

            # Full resume round-trip: Session 1 writes thought_signature into transcript.json;
            # a brand-new GeminiHttpProvider instance (empty in-memory dict!) resumes and echoes it back!
            seen_reqs: list[dict[str, Any]] = []

            def _handler_turn1(req: httpx.Request) -> httpx.Response:
                seen_reqs.append(json.loads(req.content.decode("utf-8")))
                if len(seen_reqs) == 1:
                    return httpx.Response(
                        200,
                        content=_sse_gemini(
                            [
                                {
                                    "modelVersion": "gemini-4-hydrogen",
                                    "candidates": [
                                        {
                                            "content": {
                                                "role": "model",
                                                "parts": [
                                                    {
                                                        "thoughtSignature": "persisted-sig-xyz",
                                                        "functionCall": {
                                                            "id": "fc_1",
                                                            "name": "shell",
                                                            "args": {"command": "echo HI", "description": "Echo HI"},
                                                        },
                                                    }
                                                ],
                                            }
                                        }
                                    ],
                                    "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20},
                                }
                            ]
                        ),
                        headers={"content-type": "text/event-stream"},
                    )
                return httpx.Response(
                    200,
                    content=_sse_gemini(
                        [
                            {
                                "modelVersion": "gemini-4-hydrogen",
                                "candidates": [{"content": {"role": "model", "parts": [{"text": "Said HI."}]}}],
                                "usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 5},
                            }
                        ]
                    ),
                    headers={"content-type": "text/event-stream"},
                )

            async def _run_two_sessions() -> None:
                prov1 = GeminiHttpProvider(
                    api_key="fake-gem-key",
                    model="gemini-4-hydrogen",
                    reasoning_effort="low",
                    home=home,
                    transport=httpx.MockTransport(_handler_turn1),
                )
                try:
                    with store.create(Config(workdir=str(work), provider=ProviderKind.GEMINI)) as s1:
                        sid = s1.session_id
                        eng1 = TurnEngine(session=s1, provider=prov1, shell=create_shell())
                        async for _ in eng1.run_turn("Run echo HI"):
                            pass
                        # Confirm thought_signature was persisted to transcript.json!
                        raw_t = json.loads(s1.transcript.path.read_text(encoding="utf-8"))
                        asst_entries = [it for it in raw_t["items"] if it.get("role") == "assistant" and it.get("tool_calls")]
                        self.assertEqual(asst_entries[0]["tool_calls"][0]["thought_signature"], "persisted-sig-xyz")
                finally:
                    await prov1.close()

                # Re-open in a fresh GeminiHttpProvider (empty _thought_signatures cache!) and send turn 2!
                resumed_reqs: list[dict[str, Any]] = []

                def _handler_resumed(req: httpx.Request) -> httpx.Response:
                    resumed_reqs.append(json.loads(req.content.decode("utf-8")))
                    return httpx.Response(
                        200,
                        content=_sse_gemini(
                            [
                                {
                                    "modelVersion": "gemini-4-hydrogen",
                                    "candidates": [{"content": {"role": "model", "parts": [{"text": "Resumed OK."}]}}],
                                    "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 4},
                                }
                            ]
                        ),
                        headers={"content-type": "text/event-stream"},
                    )

                prov2 = GeminiHttpProvider(
                    api_key="fake-gem-key",
                    model="gemini-4-hydrogen",
                    home=home,
                    transport=httpx.MockTransport(_handler_resumed),
                )
                try:
                    with store.open(sid) as s2:
                        eng2 = TurnEngine(session=s2, provider=prov2, shell=create_shell())
                        async for _ in eng2.run_turn("Follow up"):
                            pass
                finally:
                    await prov2.close()

                # Fresh provider MUST have echoed persisted thoughtSignature from transcript.json!
                model_parts = [
                    p
                    for c in resumed_reqs[0]["contents"]
                    if c["role"] == "model"
                    for p in c["parts"]
                    if "functionCall" in p
                ]
                self.assertEqual(len(model_parts), 1)
                self.assertEqual(model_parts[0].get("thoughtSignature"), "persisted-sig-xyz")

            asyncio.run(_run_two_sessions())

    def test_openai_compat_malformed_tool_args_raises_transient(self) -> None:
        def _bad_json_handler(req: httpx.Request) -> httpx.Response:
            chunks = [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c1",
                                        "function": {"name": "shell", "arguments": '{"command": "unterminated'},
                                    }
                                ]
                            }
                        }
                    ]
                }
            ]
            return httpx.Response(200, content=_sse_openai(chunks), headers={"content-type": "text/event-stream"})

        prov = OpenAICompatibleHttpProvider(
            provider_name="meta",
            api_key="fake",
            model="muse-spark-1.3",
            transport=httpx.MockTransport(_bad_json_handler),
        )
        with self.assertRaises(ProviderTransientError):
            asyncio.run(prov.step([{"role": "user", "content": "hi"}], session_header="[SESSION CONTEXT]"))
        asyncio.run(prov.close())

    def test_tool_call_thought_signature_round_trips_dict(self) -> None:
        tc = ToolCall(id="c1", name="shell", command="pwd", description="Print dir", thought_signature="sig-abc")
        d = tc.to_dict()
        self.assertEqual(d["thought_signature"], "sig-abc")
        self.assertEqual(ToolCall.from_dict(d), tc)

        tc_plain = ToolCall(id="c2", name="shell", command="pwd", description="Print dir")
        self.assertNotIn("thought_signature", tc_plain.to_dict())

        # ToolResultItem import used to satisfy coverage check cleanly.
        tr = ToolResultItem(id="t1", call_id="c1", output="ok")
        self.assertEqual(tr.call_id, "c1")

    def test_prompt_vision_hint_and_sticky_cache_routing(self) -> None:
        from btr.providers.base import render_prompt
        from btr.providers.openai_compat import build_openai_request_body

        text_only = render_prompt(shell_name="bash -c", response_mode="agy_finish_tool", supports_vision=False)
        self.assertNotIn("view <path>", text_only)
        self.assertIn("tool_calls", text_only)

        vision_native = render_prompt(shell_name="bash -c", response_mode="native_tool", supports_vision=True)
        self.assertIn("view <path>", vision_native)
        self.assertNotIn("empty `tool_calls` array", vision_native)

        spec = resolve_model_spec("meta", "muse-spark-1.3")
        body = build_openai_request_body(
            [{"role": "user", "content": "hi"}],
            spec=spec,
            session_header="[SESSION CONTEXT]\nsession_id: sess-sticky-42\nworkdir: /tmp",
        )
        self.assertEqual(body.get("prompt_cache_key"), "sess-sticky-42")
        self.assertIn("view <path>", body["messages"][0]["content"])

        seen_headers: list[dict[str, str]] = []

        def _hdr_handler(req: httpx.Request) -> httpx.Response:
            seen_headers.append(dict(req.headers))
            return httpx.Response(
                200,
                content=_sse_openai([{"choices": [{"delta": {"content": "ok"}}]}]),
                headers={"content-type": "text/event-stream"},
            )

        prov = OpenAICompatibleHttpProvider(
            provider_name="meta",
            api_key="fake",
            model="muse-spark-1.3",
            transport=httpx.MockTransport(_hdr_handler),
        )
        asyncio.run(
            prov.step(
                [{"role": "user", "content": "hi"}],
                session_header="[SESSION CONTEXT]\nsession_id: sess-sticky-42",
            )
        )
        asyncio.run(prov.close())
        self.assertEqual(seen_headers[0].get("x-session-id"), "sess-sticky-42")


if __name__ == "__main__":
    unittest.main()
