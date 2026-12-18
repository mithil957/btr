"""Opt-in live end-to-end smoke test against GitHub Copilot CLI (`BTR_LIVE_COPILOT=1`)."""
from __future__ import annotations

import asyncio
import os
import shlex
import tempfile
import unittest
from pathlib import Path

from btr.config import Config
from btr.events import RunFinishedEvent
from btr.memory import MemoryReader
from btr.providers.copilot import CopilotProvider
from btr.runtime import SessionRuntime
from btr.session import SessionStore


@unittest.skipUnless(os.environ.get("BTR_LIVE_COPILOT") == "1", "Set BTR_LIVE_COPILOT=1 to run live Copilot test")
class TestCopilotLive(unittest.TestCase):
    def test_live_multi_turn_shell_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "btr_home"
            cop_home = root / "cop_home"
            cop_home.mkdir()
            workdir = root / "work"
            workdir.mkdir()
            (workdir / "hello.txt").write_text("COPILOT_CANARY_4042\n", encoding="utf-8")

            raw_cmd = os.environ.get("BTR_COPILOT_CMD")
            copilot_bin = shlex.split(raw_cmd) if raw_cmd else None
            provider = CopilotProvider(
                home=home,
                copilot_bin=copilot_bin,
                copilot_home=cop_home,
                cleanup_sessions=True,
                shell_name="pwsh" if os.name == "nt" else "bash -c",
            )
            store = SessionStore(home)
            cfg = Config(workdir=str(workdir), max_turns=6, cleanup_sessions=True)

            async def _run() -> tuple[RunFinishedEvent, int, str]:
                async with SessionRuntime.pending(store=store, config=cfg, provider=provider) as runtime:
                    finished: RunFinishedEvent | None = None
                    async for ev in runtime.run_turn(
                        "Run a shell command to read hello.txt in the current working directory and report its exact contents."
                    ):
                        if isinstance(ev, RunFinishedEvent):
                            finished = ev
                    assert finished is not None and runtime.session is not None
                    return finished, runtime.session.meta.input_tokens, runtime.session.meta.model

            finished, input_tokens, model = asyncio.run(_run())
            self.assertEqual(finished.status, "done", msg=finished.response)
            self.assertIn("COPILOT_CANARY_4042", finished.response)
            self.assertGreaterEqual(finished.tool_calls, 1)
            self.assertGreater(input_tokens, 0)
            self.assertTrue(model)

            # SessionRuntime's AsyncExitStack deterministically cleaned up ephemeral Copilot state!
            ss_dir = cop_home / "session-state"
            remaining = [p for p in ss_dir.iterdir() if p.is_dir() and not p.name.startswith(".")] if ss_dir.is_dir() else []
            self.assertEqual(remaining, [])

            with MemoryReader(home / "memory.db") as reader:
                hits = reader.search("COPILOT_CANARY_4042")
                self.assertGreaterEqual(len(hits["hits"]), 1)


if __name__ == "__main__":
    unittest.main()
