"""Opt-in live smoke test against real `agy` CLI (run with BTR_LIVE_AGY=1)."""
from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path

from btr.config import Config
from btr.events import RunFinishedEvent
from btr.memory import MemoryReader
from btr.runtime import SessionRuntime
from btr.session import SessionStore


@unittest.skipUnless(os.environ.get("BTR_LIVE_AGY") == "1", "Set BTR_LIVE_AGY=1 to run live agy smoke test")
class TestAgyLive(unittest.TestCase):
    def test_live_two_turn_shell_and_memory_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "btr_home"
            workdir = root / "work"
            workdir.mkdir()
            (workdir / "alpha.txt").write_text("BTR_CANARY_VALUE=4242\n", encoding="utf-8")

            store = SessionStore(home)
            cfg = Config(
                workdir=str(workdir),
                model="gemini-4-hydrogen-low",
                max_turns=6,
                cleanup_sessions=True,
            )

            async def _run() -> RunFinishedEvent:
                async with SessionRuntime.pending(store=store, config=cfg) as runtime:
                    finished: RunFinishedEvent | None = None
                    async for ev in runtime.run_turn(
                        "Use the shell to read alpha.txt and run `toolbox list`. "
                        "Reply with the exact value of BTR_CANARY_VALUE and the tool names from toolbox."
                    ):
                        if isinstance(ev, RunFinishedEvent):
                            finished = ev
                    assert finished is not None
                    return finished

            finished = asyncio.run(_run())
            self.assertEqual(
                finished.status,
                "done",
                msg=f"unexpected status={finished.status}, reply={finished.response}",
            )
            self.assertIn("4242", finished.response)
            self.assertIn("mem", finished.response)
            self.assertGreaterEqual(finished.tool_calls, 1)

            with MemoryReader(home / "memory.db") as reader:
                hits = reader.search("BTR_CANARY_VALUE")
                self.assertGreaterEqual(len(hits["hits"]), 1)


if __name__ == "__main__":
    unittest.main()
