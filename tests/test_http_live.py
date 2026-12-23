"""Opt-in live 3-turn HTTP smoke tests (`BTR_LIVE_HTTP=1 uv run pytest tests/test_http_live.py -v`).

Exercises real multi-turn tool calling, SSE streaming deltas, prompt caching, resume with persisted
`thought_signature`, and `view <png>` vision across Meta (Muse Spark 1.3), DeepSeek (V4.1 Flash),
and Gemini (4 Hydrogen).
"""
from __future__ import annotations

import asyncio
import os
import struct
import tempfile
import unittest
from pathlib import Path

from btr.auth import resolve_api_key
from btr.config import Config, ensure_home
from btr.engine import TurnEngine
from btr.events import RunFinishedEvent, TextDeltaEvent, ToolEndEvent
from btr.providers.gemini import GeminiHttpProvider
from btr.providers.openai_compat import OpenAICompatibleHttpProvider
from btr.registry import create_shell
from btr.session import SessionStore
from btr.types import ProviderKind

_RUN_LIVE = os.environ.get("BTR_LIVE_HTTP") == "1"


def _solid_red_png() -> bytes:
    """Create a valid 16x16 solid-red PNG using stdlib zlib only."""
    import zlib

    w, h = 16, 16

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + (b"\xff\x00\x00" * w) for _ in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


@unittest.skipUnless(_RUN_LIVE, "Set BTR_LIVE_HTTP=1 to run live HTTP provider smoke tests")
class TestHttpLive(unittest.TestCase):
    def _run_3turn_smoke(
        self,
        *,
        provider_kind: ProviderKind,
        model: str,
        marker: str,
        check_vision: bool = False,
        check_resume: bool = False,
    ) -> None:
        key = resolve_api_key(provider_kind.value)
        if not key:
            self.skipTest(f"No API key available for {provider_kind.value}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            work = root / "work"
            work.mkdir()
            (work / "secret_marker.txt").write_text(f"{marker}\n", encoding="utf-8")
            if check_vision:
                (work / "swatch.png").write_bytes(_solid_red_png())

            def _make_provider() -> GeminiHttpProvider | OpenAICompatibleHttpProvider:
                if provider_kind == ProviderKind.GEMINI:
                    return GeminiHttpProvider(
                        api_key=key,
                        model=model,
                        reasoning_effort="low",
                        home=home,
                    )
                return OpenAICompatibleHttpProvider(
                    provider_name=provider_kind.value,
                    api_key=key,
                    model=model,
                    reasoning_effort="low",
                    home=home,
                )

            store = SessionStore(home)

            async def _drive() -> None:
                prov = _make_provider()
                try:
                    with store.create(Config(workdir=str(work), provider=provider_kind, model=model)) as sess:
                        sid = sess.session_id
                        eng = TurnEngine(session=sess, provider=prov, shell=create_shell())

                        # Turn 1 (2 model calls): shell tool read + report marker.
                        t1_deltas: list[str] = []
                        t1_tools: list[ToolEndEvent] = []
                        fin1: RunFinishedEvent | None = None
                        async for ev in eng.run_turn(
                            "Use the shell tool to read `secret_marker.txt` and reply with its exact text."
                        ):
                            if isinstance(ev, TextDeltaEvent):
                                t1_deltas.append(ev.text)
                            elif isinstance(ev, ToolEndEvent):
                                t1_tools.append(ev)
                            elif isinstance(ev, RunFinishedEvent):
                                fin1 = ev
                        assert fin1 is not None
                        self.assertEqual(fin1.status, "done")
                        self.assertGreaterEqual(len(t1_tools), 1)
                        self.assertIn(marker, fin1.response)
                        self.assertTrue(t1_deltas)
                        self.assertGreater(sess.meta.last_context_tokens, 0)

                        # Turn 2: optional vision check via `view swatch.png`, or quick follow-up.
                        if check_vision:
                            fin2: RunFinishedEvent | None = None
                            async for ev in eng.run_turn(
                                "Run `view swatch.png` using the shell tool and tell me what solid color the image is."
                            ):
                                if isinstance(ev, RunFinishedEvent):
                                    fin2 = ev
                            assert fin2 is not None
                            self.assertEqual(fin2.status, "done")
                            self.assertIn("red", fin2.response.lower())
                        else:
                            fin2 = None
                            async for ev in eng.run_turn("Reply with ONLY the word: READY"):
                                if isinstance(ev, RunFinishedEvent):
                                    fin2 = ev
                            assert fin2 is not None
                            self.assertEqual(fin2.status, "done")
                            self.assertIn("READY", fin2.response.upper())
                finally:
                    await prov.close()

                # Turn 3 (fresh provider instance after session close -> verifies resume & persisted thoughtSignature!).
                if check_resume:
                    prov2 = _make_provider()
                    try:
                        with store.open(sid) as sess2:
                            eng2 = TurnEngine(session=sess2, provider=prov2, shell=create_shell())
                            fin3: RunFinishedEvent | None = None
                            async for ev in eng2.run_turn("What was the exact marker inside secret_marker.txt?"):
                                if isinstance(ev, RunFinishedEvent):
                                    fin3 = ev
                            assert fin3 is not None
                            self.assertEqual(fin3.status, "done")
                            self.assertIn(marker, fin3.response)
                    finally:
                        await prov2.close()

            asyncio.run(_drive())

    def test_live_meta_muse_spark_13(self) -> None:
        self._run_3turn_smoke(
            provider_kind=ProviderKind.META,
            model="muse-spark-1.3",
            marker="META_SPARK_LIVE_741",
            check_vision=True,
            check_resume=True,
        )

    def test_live_deepseek_flash(self) -> None:
        self._run_3turn_smoke(
            provider_kind=ProviderKind.DEEPSEEK,
            model="deepseek-flash",
            marker="DEEPSEEK_FLASH_LIVE_852",
            check_vision=False,
            check_resume=True,
        )

    def test_live_gemini_4_hydrogen(self) -> None:
        self._run_3turn_smoke(
            provider_kind=ProviderKind.GEMINI,
            model="gemini-4-hydrogen",
            marker="GEMINI_HYDROGEN_LIVE_963",
            check_vision=True,
            check_resume=True,
        )


if __name__ == "__main__":
    unittest.main()
