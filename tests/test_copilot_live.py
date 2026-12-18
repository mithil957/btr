"""Opt-in live end-to-end smoke test against GitHub Copilot CLI (`BTR_LIVE_COPILOT=1`)."""
from __future__ import annotations

import asyncio
import os
import shlex
import tempfile
import unittest
from pathlib import Path

from btr.agent import Agent
from btr.memory import MemoryReader
from btr.providers.copilot import CopilotProvider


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
            agent = Agent(workdir=workdir, home=home, max_turns=6, provider=provider)
            try:
                status, reply = agent.submit(
                    "Run a shell command to read hello.txt in the current working directory and report its exact contents."
                )
            finally:
                agent.close(cleanup=True)
                asyncio.run(provider.cleanup())

            self.assertEqual(status, "done", msg=reply)
            self.assertIn("COPILOT_CANARY_4042", reply)
            self.assertGreaterEqual(agent.meta["tool_calls"], 1)
            self.assertGreater(agent.meta["input_tokens"], 0)
            self.assertTrue(agent.meta["model"])

            # Verify ephemeral Copilot session-state directory was cleaned up
            ss_dir = cop_home / "session-state"
            remaining = [p for p in ss_dir.iterdir() if p.is_dir() and not p.name.startswith(".")] if ss_dir.is_dir() else []
            self.assertEqual(remaining, [])

            with MemoryReader(home / "memory.db") as reader:
                hits = reader.search("COPILOT_CANARY_4042")
                self.assertGreaterEqual(len(hits["hits"]), 1)


if __name__ == "__main__":
    unittest.main()
