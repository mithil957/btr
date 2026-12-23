"""Unit tests for shared REPL/ACP slash-command parsing and dispatch (`btr.commands`)."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from typing import Any

from btr.commands import (
    dispatch_slash_command,
    parse_export_args,
    parse_merge_args,
)
from btr.config import Config, ensure_home
from btr.providers.base import Provider, TurnResult, Usage
from btr.runtime import SessionRuntime
from btr.session import SessionStore


class _StubProvider(Provider):
    name = "stub"

    async def step(self, items: Any, *, session_header: str, reset: bool = False) -> TurnResult:
        return TurnResult(text="stub reply", tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5))


class TestSharedCommands(unittest.TestCase):
    def test_parse_export_and_merge_args(self) -> None:
        ea = parse_export_args("out.md --full")
        self.assertEqual(ea.explicit_path, "out.md")
        self.assertTrue(ea.include_tools)

        with self.assertRaises(ValueError):
            parse_export_args("--bogus")
        with self.assertRaises(ValueError):
            parse_export_args("a.md b.md")

        ma = parse_merge_args('branch-1 --replay --summary "All green"')
        self.assertEqual(ma.branch_query, "branch-1")
        self.assertTrue(ma.replay)
        self.assertEqual(ma.summary, "All green")

        ma_eq = parse_merge_args("branch-2 --summary=Done")
        self.assertEqual(ma_eq.summary, "Done")
        self.assertFalse(ma_eq.replay)

        with self.assertRaises(ValueError):
            parse_merge_args("")
        with self.assertRaises(ValueError):
            parse_merge_args("b1 --summary")
        with self.assertRaises(ValueError):
            parse_merge_args("b1 --unknown")

    def test_dispatch_shared_commands_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = ensure_home(root / "home")
            work = root / "work"
            work.mkdir()
            store = SessionStore(home)

            def _factory(*, home: Path, config: Config, shell_name: str) -> Provider:
                return _StubProvider()

            rt = SessionRuntime.pending(store=store, config=Config(workdir=str(work)), provider_factory=_factory)

            async def _run_turn(target: SessionRuntime, prompt: str) -> None:
                async for _ in target.run_turn(prompt):
                    pass

            try:
                # Pre-prompt commands work without materializing.
                ctx_pre = dispatch_slash_command("/context", "", rt, show_thinking=True)
                self.assertIn("thinking:   on", ctx_pre.message)
                self.assertIn("(not started yet)", ctx_pre.message)

                ren = dispatch_slash_command("/rename", "My Session", rt)
                self.assertIn("My Session", ren.message)
                self.assertEqual(rt.title, "My Session")

                mod = dispatch_slash_command("/model", "test-model", rt)
                self.assertIn("test-model", mod.message)
                self.assertEqual(rt.model, "test-model")

                # Materialize with 1 turn, then test /export, /fork, /merge, /rewind.
                asyncio.run(_run_turn(rt, "First prompt"))

                exp_path = root / "exported.md"
                exp = dispatch_slash_command("/export", f"{exp_path} --full", rt)
                self.assertFalse(exp.is_error)
                self.assertTrue(exp_path.is_file())
                assert exp.meta is not None
                self.assertEqual(exp.meta["exportPath"], str(exp_path.resolve()))

                # Self-merge is rejected cleanly everywhere.
                self_m = dispatch_slash_command("/merge", rt.session_id, rt)
                self.assertTrue(self_m.is_error)
                self.assertIn("into itself", self_m.message)

                # Fork, advance branch, then merge back into main.
                fk = dispatch_slash_command("/fork", "Branch A", rt)
                assert fk.new_runtime is not None
                branch_rt = fk.new_runtime
                try:
                    asyncio.run(_run_turn(branch_rt, "Branch discovery"))
                    branch_id = branch_rt.session_id
                finally:
                    asyncio.run(branch_rt.aclose())

                mg = dispatch_slash_command("/merge", f'{branch_id} --summary "Adopted fix"', rt)
                self.assertFalse(mg.is_error)
                self.assertIn(f"Merged {branch_id}", mg.message)
                assert mg.meta is not None
                self.assertEqual(mg.meta["mergedBranchId"], branch_id)

                # Rewind before turn 1.
                rw = dispatch_slash_command("/rewind", "1", rt)
                self.assertFalse(rw.is_error)
                self.assertIn("Rewound before prompt #1", rw.message)
                self.assertEqual(rw.rewound_prompt, "First prompt")

                # Unknown slash command reports handled=False.
                unk = dispatch_slash_command("/unknown", "", rt)
                self.assertFalse(unk.handled)
            finally:
                asyncio.run(rt.aclose())


if __name__ == "__main__":
    unittest.main()
