"""Opt-in live smoke test against real `agy` CLI (run with BTR_LIVE_AGY=1)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from btr.agent import Agent
from btr.memory import MemoryReader


@unittest.skipUnless(os.environ.get("BTR_LIVE_AGY") == "1", "Set BTR_LIVE_AGY=1 to run live agy smoke test")
class TestAgyLive(unittest.TestCase):
    def test_live_two_turn_shell_and_memory_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "btr_home"
            workdir = root / "work"
            workdir.mkdir()
            (workdir / "alpha.txt").write_text("BTR_CANARY_VALUE=4242\n", encoding="utf-8")

            agent = Agent(
                workdir=workdir,
                home=home,
                model="gemini-4-hydrogen-low",
                max_turns=6,
                cleanup_agy_sessions=True,
            )
            try:
                status, reply = agent.submit(
                    "Use the shell to read alpha.txt and run `toolbox list`. "
                    "Reply with the exact value of BTR_CANARY_VALUE and the tool names from toolbox."
                )
            finally:
                agent.close(cleanup=True)

            self.assertEqual(status, "done", msg=f"unexpected status={status}, reply={reply}")
            self.assertIn("4242", reply)
            self.assertIn("mem", reply)
            self.assertGreaterEqual(agent.meta["tool_calls"], 1)

            with MemoryReader(home / "memory.db") as reader:
                hits = reader.search("BTR_CANARY_VALUE")
                self.assertGreaterEqual(len(hits["hits"]), 1)


if __name__ == "__main__":
    unittest.main()
