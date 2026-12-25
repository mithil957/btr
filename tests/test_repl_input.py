"""Tests for robust multiline REPL input, bracketed/burst paste, chips, history, completion, and PTY E2E."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import select
import subprocess
import sys
import tempfile
import time
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output.defaults import DummyOutput

from btr.cli import _run_repl
from btr.config import Config, ensure_home
from btr.providers.base import Provider, TurnResult, Usage
from btr.repl_input import (
    PasteStore,
    ReplInputSession,
    format_repl_help,
    normalize_submitted_prompt,
    parse_history_file,
    sanitize_pasted_text,
)
from btr.runtime import SessionRuntime
from btr.session import SessionStore
from btr.types import TranscriptItem, UserItem


class _RecordingProvider(Provider):
    name = "mock-repl-input"

    def __init__(self) -> None:
        self.model: str | None = "mock-model"
        self.prompts: list[str] = []
        self.loop_ids: list[int] = []

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        self.loop_ids.append(id(asyncio.get_running_loop()))
        user_items = [it.content for it in items if isinstance(it, UserItem)]
        if user_items:
            self.prompts.append(user_items[-1])
        return TurnResult(text=f"ack #{len(self.prompts)}", tool_calls=[], usage=Usage(input_tokens=20, output_tokens=5))


class TestPasteAndHistoryHelpers(unittest.TestCase):
    def test_sanitize_pasted_text_normalizes_cr_crlf_and_strips_ansi(self) -> None:
        raw = "\x1b[31mred\x1b[0m\r\nline2\rline3\tindented\x1b]0;title\x07\x00ok 日本語"
        clean = sanitize_pasted_text(raw)
        self.assertEqual(clean, "red\nline2\nline3\tindentedok 日本語")

    def test_normalize_submitted_prompt_preserves_multiline_indentation(self) -> None:
        self.assertEqual(normalize_submitted_prompt("   \n\t  "), "")
        self.assertEqual(normalize_submitted_prompt("  hello world  "), "hello world")
        indented = "\n\n    def f(x):\n        return x + 1\n\n"
        self.assertEqual(normalize_submitted_prompt(indented), "    def f(x):\n        return x + 1")

    def test_paste_store_inline_vs_chip_and_non_recursive_expand(self) -> None:
        store = PasteStore(collapse_min_lines=6, collapse_min_chars=120)
        # Single-line paste with trailing newline stays on one line.
        self.assertEqual(store.register_paste("single line\n"), "single line")
        self.assertFalse(store.has_entries)

        # Short multiline paste (3 lines) stays inline.
        self.assertEqual(store.register_paste("a\rb\rc"), "a\nb\nc")
        self.assertFalse(store.has_entries)

        # Large multiline paste (>= 6 lines) becomes a chip, and literal chip text inside is NOT re-expanded.
        block1 = "\n".join(f"row {i}" for i in range(1, 8)) + "\n[Pasted #2 · 6 lines]"
        tok1 = store.register_paste(block1)
        self.assertEqual(tok1, "[Pasted #1 · 8 lines]")

        block2 = "\n".join(f"second {i}" for i in range(1, 7))
        tok2 = store.register_paste(block2)
        self.assertEqual(tok2, "[Pasted #2 · 6 lines]")

        # Single long line collapses by char count.
        long_line = "x" * 150
        tok3 = store.register_paste(long_line)
        self.assertEqual(tok3, "[Pasted #3 · 150 chars]")

        self.assertEqual(store.token_ending_at(f"prefix {tok1}"), tok1)
        self.assertEqual(store.token_starting_at(f"{tok2} suffix"), tok2)

        expanded = store.expand(f"First: {tok1} | Second: {tok2} | Third: {tok3}")
        self.assertEqual(expanded, f"First: {block1} | Second: {block2} | Third: {long_line}")

    def test_parse_history_file_supports_libedit_readline_and_multiline_ptk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hp = Path(td) / "history"
            hp.write_text(
                "_HiStOrY_V2_\n"
                "hello\\040world\n"
                "hello\\040world\n"
                "/context\n"
                "\n# 2026-12-24 13:00:00\n"
                "+line one\n"
                "+line two\n"
                "\n# 2026-12-24 13:01:00\n"
                "+line one\n"
                "+line two\n"
                "\n# 2026-12-24 13:02:00\n"
                "+final prompt\n",
                encoding="utf-8",
            )
            entries = parse_history_file(hp)
            self.assertEqual(entries, ["hello world", "/context", "line one\nline two", "final prompt"])

    def test_lazy_import_does_not_load_prompt_toolkit(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, btr, btr.cli, btr.repl_input; "
                "assert 'prompt_toolkit' not in sys.modules, 'prompt_toolkit eagerly imported!'; "
                "assert 'httpx' not in sys.modules, 'httpx eagerly imported!'",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_format_repl_help_documents_shortcuts(self) -> None:
        help_txt = format_repl_help()
        self.assertIn("/resume [id]", help_txt)
        self.assertIn("Shift+Enter", help_txt)
        self.assertIn("Multiline paste", help_txt)


class TestReplInputSession(unittest.TestCase):
    def _run_prompt_sequence(
        self,
        key_chunks: list[str | tuple[float, str]],
        *,
        history_path: Path | None = None,
        get_recent_sessions: Any = None,
        open_in_editor: Any = None,
        collapse_min_lines: int = 6,
        collapse_min_chars: int = 500,
    ) -> tuple[str, ReplInputSession]:
        async def _go() -> tuple[str, ReplInputSession]:
            with create_pipe_input() as inp:
                session = ReplInputSession(
                    history_path=history_path,
                    color=False,
                    get_recent_sessions=get_recent_sessions,
                    open_in_editor=open_in_editor,
                    input=inp,
                    output=DummyOutput(),
                    enable_modify_other_keys=False,
                    collapse_min_lines=collapse_min_lines,
                    collapse_min_chars=collapse_min_chars,
                )

                async def _feeder() -> None:
                    await asyncio.sleep(0.02)
                    for item in key_chunks:
                        if isinstance(item, tuple):
                            delay, text = item
                            await asyncio.sleep(delay)
                            inp.send_text(text)
                        else:
                            inp.send_text(item)
                            await asyncio.sleep(0.01)

                feed_task = asyncio.create_task(_feeder())
                try:
                    result = await asyncio.wait_for(session.prompt_async(title="test"), timeout=5.0)
                finally:
                    await feed_task
                return result, session

        return asyncio.run(_go())

    def test_bracketed_multiline_paste_is_single_prompt_never_queued(self) -> None:
        banner_clip = (
            "│  thinking: on  ·  memory: 98 sessions / 26,694 events\r"
            "│  workdir : /Users/mithil\r"
            "╰─ /edit  /quit\r"
            "btr> as"
        )
        result, _ = self._run_prompt_sequence(
            [
                f"\x1b[200~{banner_clip}\x1b[201~",
                " explain",
                "\r",
            ]
        )
        self.assertEqual(
            result,
            "│  thinking: on  ·  memory: 98 sessions / 26,694 events\n"
            "│  workdir : /Users/mithil\n"
            "╰─ /edit  /quit\n"
            "btr> as explain",
        )

    def test_large_paste_collapses_to_chip_expands_on_submit_and_saves_expanded_history(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hist_path = Path(td) / "history"
            big_paste = "\n".join(f"trace line {i}" for i in range(1, 10))
            result, _ = self._run_prompt_sequence(
                [
                    f"\x1b[200~{big_paste}\x1b[201~",
                    " please fix",
                    "\r",
                ],
                history_path=hist_path,
            )
            expected = f"{big_paste} please fix"
            self.assertEqual(result, expected)
            # Persisted history must contain the real expanded content, never the dead chip placeholder.
            saved = parse_history_file(hist_path)
            self.assertEqual(saved, [expected])

    def test_atomic_backspace_and_delete_on_paste_chip(self) -> None:
        big_paste = "\n".join(f"line {i}" for i in range(1, 9))
        # Backspace after chip removes whole chip in one keypress.
        res1, _ = self._run_prompt_sequence(
            [
                "keep ",
                f"\x1b[200~{big_paste}\x1b[201~",
                "\x7f",  # Backspace deletes entire chip!
                "clean\r",
            ]
        )
        self.assertEqual(res1, "keep clean")

        # Ctrl+A then Delete removes whole chip at cursor start.
        res2, _ = self._run_prompt_sequence(
            [
                f"\x1b[200~{big_paste}\x1b[201~",
                " tail",
                "\x01",       # Ctrl+A -> start of line
                "\x1b[3~",    # Delete -> deletes entire chip!
                "\r",
            ]
        )
        self.assertEqual(res2, "tail")

    def test_non_bracketed_burst_paste_does_not_submit_separate_turns(self) -> None:
        result, _ = self._run_prompt_sequence(
            [
                "first line\rsecond line\rthird line\r",
                (0.10, "\r"),
            ]
        )
        self.assertEqual(result, "first line\nsecond line\nthird line")

    def test_shift_enter_alt_enter_ctrl_j_and_trailing_backslash_insert_newlines(self) -> None:
        result, _ = self._run_prompt_sequence(
            [
                "a",
                "\x1b[13;2u",      # CSI-u Shift+Enter
                "b",
                "\x1b[27;2;13~",   # xterm modifyOtherKeys Shift+Enter
                "c",
                "\x1b\r",          # Alt+Enter
                "d",
                "\n",              # Ctrl+J
                "e\\",             # trailing backslash + Enter
                "\r",
                "f",
                "\x1b[27;2;32~",   # Shift+Space -> normal space
                "g",
                "\r",
            ]
        )
        self.assertEqual(result, "a\nb\nc\nd\ne\nf g")

    def test_slash_completion_and_single_enter_submission(self) -> None:
        # 1. Typing a full command + single Enter submits immediately (menu does not swallow Enter).
        res_direct, _ = self._run_prompt_sequence(["/help\r"])
        self.assertEqual(res_direct, "/help")

        # 2. Unique Tab completion applies immediately so Enter submits cleanly.
        res_tab, _ = self._run_prompt_sequence(["/qu\t\r"])
        self.assertEqual(res_tab, "/quit")

        # 3. Navigating completion menu with Down + Enter applies completion without submitting yet.
        res_menu, _ = self._run_prompt_sequence(
            [
                "/re",
                "\x1b[B",  # Down selects first match (/resume )
                "\r",      # Applies `/resume `
                "sess-123\r",
            ]
        )
        self.assertEqual(res_menu, "/resume sess-123")

        # 4. Argument completion for `/thinking `.
        res_arg, _ = self._run_prompt_sequence(["/thinking o", "\x1b[B", "\r", "\r"])
        self.assertEqual(res_arg, "/thinking on")

        # 5. Session ID completion for `/resume `.
        recent = [{"session_id": "20261224-abcdef", "title": "Fix Paste"}]
        res_sess, _ = self._run_prompt_sequence(
            ["/resume abc", "\t", "\r"],
            get_recent_sessions=lambda: recent,
        )
        self.assertEqual(res_sess, "/resume 20261224-abcdef")

        # 6. Tab cycling across multiple matches + Enter accept + argument + Enter submit.
        res_cycle, _ = self._run_prompt_sequence(["/re\t\t\r", (0.02, "1\r")])
        self.assertEqual(res_cycle, "/rewind 1")

    def test_ctrl_c_clears_buffer_and_double_ctrl_c_exits(self) -> None:
        # Ctrl+C on non-empty pasted text clears input without exiting.
        res, _ = self._run_prompt_sequence(
            [
                "\x1b[200~bad1\nbad2\nbad3\x1b[201~",
                "\x03",  # Clears buffer
                "real prompt\r",
            ]
        )
        self.assertEqual(res, "real prompt")

        # Single Ctrl+C on empty prompt arms exit, typing recovers cleanly.
        res2, _ = self._run_prompt_sequence(["\x03", "recovered\r"])
        self.assertEqual(res2, "recovered")

        # Double Ctrl+C on empty prompt raises EOFError.
        with self.assertRaises(EOFError):
            self._run_prompt_sequence(["\x03", "\x03"])

    def test_ctrl_d_deletes_char_when_nonempty_and_exits_when_empty(self) -> None:
        res, _ = self._run_prompt_sequence(["ab", "\x01", "\x04", "\r"])
        self.assertEqual(res, "b")

        with self.assertRaises(EOFError):
            self._run_prompt_sequence(["\x04"])

    def test_ctrl_g_opens_editor_with_expanded_paste_chips(self) -> None:
        seen_initial: list[str] = []

        def _fake_editor(initial: str) -> str:
            seen_initial.append(initial)
            return initial + "\n-- edited"

        big_paste = "\n".join(f"item {i}" for i in range(1, 8))
        res, _ = self._run_prompt_sequence(
            [
                f"\x1b[200~{big_paste}\x1b[201~",
                "\x07",        # Ctrl+G opens editor with expanded chip!
                (0.08, "\r"),  # Submit edited buffer
            ],
            open_in_editor=_fake_editor,
        )
        self.assertEqual(seen_initial, [big_paste])
        self.assertEqual(res, big_paste + "\n-- edited")

    def test_prompt_choice_async_handles_paste_and_escape_cancel(self) -> None:
        async def _go() -> tuple[str | None, str | None]:
            with create_pipe_input() as inp:
                session = ReplInputSession(
                    color=False,
                    input=inp,
                    output=DummyOutput(),
                    enable_modify_other_keys=False,
                )
                inp.send_text("\x1b[200~  2  \nignored line\x1b[201~\r")
                picked = await asyncio.wait_for(session.prompt_choice_async("Pick: "), timeout=3.0)

                inp.send_text("\x1b")
                cancelled = await asyncio.wait_for(session.prompt_choice_async("Pick: "), timeout=3.0)
                return picked, cancelled

        picked, cancelled = asyncio.run(_go())
        self.assertEqual(picked, "2")
        self.assertIsNone(cancelled)


class TestReplIntegrationWithRichInput(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = ensure_home(self.root / "btr_home")
        self.workdir = self.root / "work"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_repl_end_to_end_paste_paths_rewind_prefill_and_persistent_loop(self) -> None:
        store = SessionStore(self.home)
        provider = _RecordingProvider()
        runtime = SessionRuntime.pending(
            store=store,
            config=Config(workdir=str(self.workdir)),
            provider=provider,
        )

        with create_pipe_input() as inp:
            repl_in = ReplInputSession(
                history_path=self.home / "history",
                color=False,
                input=inp,
                output=DummyOutput(),
                enable_modify_other_keys=False,
            )

            # Queue realistic user interactions across turns in a background thread.
            import threading

            def _driver() -> None:
                # 1. Paste 4 lines at once + submit -> MUST produce 1 turn, not 4!
                time.sleep(0.05)
                inp.send_text("\x1b[200~alpha\rbeta\rgamma\rdelta\x1b[201~\r")
                # 2. Send a filesystem path prompt -> MUST NOT be rejected as Unknown command!
                time.sleep(0.15)
                inp.send_text("/Users/mithil/app.py explain this\r")
                # 3. Unknown single-word slash command -> rejected cleanly.
                time.sleep(0.15)
                inp.send_text("/forking\r")
                # 4. Rewind turn 2 -> pre-fills turn 2's prompt; press Enter to re-send with edits!
                time.sleep(0.15)
                inp.send_text("/rewind 2\r")
                time.sleep(0.15)
                inp.send_text(" please\r")
                # 5. Quit cleanly.
                time.sleep(0.15)
                inp.send_text("/quit\r")

            t = threading.Thread(target=_driver, daemon=True)
            t.start()
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = _run_repl(runtime, repl_input=repl_in)
            t.join(timeout=5.0)

        self.assertEqual(rc, 0)
        self.assertEqual(
            provider.prompts,
            [
                "alpha\nbeta\ngamma\ndelta",
                "/Users/mithil/app.py explain this",
                "/Users/mithil/app.py explain this please",
            ],
        )
        # All turns shared the exact same persistent asyncio.Runner loop!
        self.assertEqual(len(set(provider.loop_ids)), 1)
        self.assertIn("Unknown command '/forking'", err.getvalue())
        self.assertIn("Rewound prompt loaded into input", err.getvalue())


@unittest.skipIf(sys.platform == "win32", "POSIX PTY test")
class TestRealPtyBracketedPasteAndShiftEnter(unittest.TestCase):
    def test_real_pty_multiline_paste_shift_enter_and_terminal_cleanup(self) -> None:
        import pty

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            work = root / "work"
            work.mkdir()
            result_json = root / "prompts.json"

            child_script = (
                "import json, sys\n"
                "from pathlib import Path\n"
                "from btr.cli import _run_repl\n"
                "from btr.config import Config, ensure_home\n"
                "from btr.providers.base import Provider, TurnResult, Usage\n"
                "from btr.runtime import SessionRuntime\n"
                "from btr.session import SessionStore\n"
                "from btr.types import UserItem\n"
                "class P(Provider):\n"
                "    name = 'pty-mock'\n"
                "    model = 'pty-m'\n"
                "    def __init__(self): self.prompts = []\n"
                "    async def step(self, items, *, session_header, reset=False):\n"
                "        u = [it.content for it in items if isinstance(it, UserItem)]\n"
                "        if u: self.prompts.append(u[-1])\n"
                "        return TurnResult(text=f'REPLY_{len(self.prompts)}', tool_calls=[], usage=Usage())\n"
                f"home = ensure_home({str(home)!r})\n"
                "p = P()\n"
                f"rt = SessionRuntime.pending(store=SessionStore(home), config=Config(workdir={str(work)!r}), provider=p)\n"
                "rc = _run_repl(rt)\n"
                f"Path({str(result_json)!r}).write_text(json.dumps(p.prompts), encoding='utf-8')\n"
                "sys.exit(rc)\n"
            )

            master_fd, slave_fd = pty.openpty()
            env = {k: v for k, v in os.environ.items() if not k.startswith("BTR_")}
            env["TERM"] = "xterm-256color"
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(
                [sys.executable, "-c", child_script],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=env,
                close_fds=True,
            )
            os.close(slave_fd)

            captured = bytearray()

            def _read_until(needle: bytes, timeout: float = 5.0) -> bool:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    r, _, _ = select.select([master_fd], [], [], 0.05)
                    if r:
                        try:
                            chunk = os.read(master_fd, 4096)
                        except OSError:
                            break
                        if not chunk:
                            break
                        captured.extend(chunk)
                        if b"\x1b[6n" in chunk:
                            os.write(master_fd, b"\x1b[5;1R")
                        if needle in captured:
                            return True
                return needle in captured

            try:
                self.assertTrue(_read_until(b"btr> "), f"Prompt never appeared; got: {captured!r}")

                # 1. Send a 4-line bracketed paste WITHOUT final Enter.
                os.write(
                    master_fd,
                    b"\x1b[200~line 1\rline 2\rline 3\rline 4\x1b[201~",
                )
                # Confirm nothing submitted prematurely!
                self.assertFalse(_read_until(b"REPLY_1", timeout=0.35), "Bracketed paste prematurely submitted!")

                # Now press Enter -> submits all 4 lines as ONE turn!
                os.write(master_fd, b"\r")
                self.assertTrue(_read_until(b"REPLY_1", timeout=5.0), f"Missing REPLY_1; got: {captured!r}")
                # Confirm NO second turn queued!
                self.assertFalse(_read_until(b"REPLY_2", timeout=0.25), "Queued ghost turn detected!")

                # Wait for Prompt #2 to enter raw mode, then type with xterm modifyOtherKeys Shift+Enter!
                self.assertTrue(_read_until(b"REPLY_1", timeout=5.0))
                prev_len = len(captured)
                deadline = time.monotonic() + 3.0
                while b"btr> " not in captured[prev_len:] and time.monotonic() < deadline:
                    if select.select([master_fd], [], [], 0.05)[0]:
                        ch = os.read(master_fd, 4096)
                        captured.extend(ch)
                        if b"\x1b[6n" in ch:
                            os.write(master_fd, b"\x1b[5;1R")
                os.write(master_fd, b"first\x1b[27;2;13~second\r")
                self.assertTrue(_read_until(b"REPLY_2", timeout=5.0), f"Missing REPLY_2; got: {captured!r}")

                # Wait for Prompt #3 to enter raw mode, then quit cleanly.
                prev_len2 = len(captured)
                deadline2 = time.monotonic() + 3.0
                while b"btr> " not in captured[prev_len2:] and time.monotonic() < deadline2:
                    if select.select([master_fd], [], [], 0.05)[0]:
                        ch = os.read(master_fd, 4096)
                        captured.extend(ch)
                        if b"\x1b[6n" in ch:
                            os.write(master_fd, b"\x1b[5;1R")
                os.write(master_fd, b"/quit\r")
                proc.wait(timeout=5.0)
                # Drain any remaining output.
                while select.select([master_fd], [], [], 0.05)[0]:
                    try:
                        chunk = os.read(master_fd, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    captured.extend(chunk)
            finally:
                with contextlib.suppress(OSError):
                    os.close(master_fd)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)

            self.assertEqual(proc.returncode, 0, f"Child failed; output: {captured!r}")
            prompts = json.loads(result_json.read_text(encoding="utf-8"))
            self.assertEqual(prompts, ["line 1\nline 2\nline 3\nline 4", "first\nsecond"])
            # Verify modifyOtherKeys was enabled and cleanly restored on exit!
            self.assertIn(b"\x1b[>4;1m", captured)
            self.assertIn(b"\x1b[>4;0m", captured)


if __name__ == "__main__":
    unittest.main()
