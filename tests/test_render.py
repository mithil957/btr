"""Tests for pure-ANSI Markdown pretty-printer, startup banner, pickers, and observer."""
from __future__ import annotations

import io
import unittest

from btr.render import (
    make_observer,
    render_banner,
    render_markdown,
    render_refresher,
    render_rewind_picker,
    render_session_picker,
    strip_ansi,
)


class TestRender(unittest.TestCase):
    def test_markdown_plain_mode_has_zero_ansi(self) -> None:
        md = (
            "# Title\n\n"
            "Some **bold**, *italic*, `code`, and [link](https://example.com).\n\n"
            "| Key | Val |\n"
            "| --- | --- |\n"
            "| a   | 1   |\n\n"
            "```python\n"
            "def f(x): return x + 1\n"
            "```\n"
        )
        plain = render_markdown(md, color=False)
        self.assertNotIn("\x1b[", plain)
        self.assertEqual(plain, md)

    def test_markdown_color_mode_formats_blocks_and_preserves_code(self) -> None:
        md = (
            "## Summary\n\n"
            "> Important note with **bold**.\n\n"
            "- First item with `foo_bar` and [docs](https://example.com)\n"
            "1. Numbered step\n\n"
            "| Name | Status |\n"
            "| --- | --- |\n"
            "| `mem` | **ok** |\n\n"
            "```python\n"
            "x = '**not_bold**'\n"
            "```\n"
            "---\n"
        )
        out = render_markdown(md, color=True, width=80)
        self.assertIn("\x1b[", out)
        plain = strip_ansi(out)
        self.assertIn("Summary", plain)
        self.assertIn("│ Important note with bold.", plain)
        self.assertIn("• First item with foo_bar and docs (https://example.com)", plain)
        self.assertIn("1. Numbered step", plain)
        self.assertIn("─┼─", plain)
        self.assertIn("╭─ python ", plain)
        # Code block contents must NOT have Markdown bold stripped
        self.assertIn("│ x = '**not_bold**'", plain)

    def test_banner_and_pickers(self) -> None:
        b = render_banner(
            session_id="20261216-210000-abcdef",
            title="UX Polish",
            model="gemini-4-neon-xhigh",
            workdir="/Users/mithil/workspace/btr",
            memory_sessions=56,
            memory_events=14981,
            parent_id="20261216-180000-111111",
            show_thinking=True,
            color=False,
            width=72,
        )
        self.assertNotIn("\x1b[", b)
        self.assertIn("20261216-210000-abcdef", b)
        self.assertIn("UX Polish", b)
        self.assertIn("from 20261216-180000-111111", b)
        self.assertIn("56 sessions / 14,981 events", b)
        self.assertIn("/rewind", b)

        sp = render_session_picker(
            [{"session_id": "s1", "updated_at": "2026-12-16T18:00:00Z", "title": "First", "cwd": "/tmp"}],
            current_id="s1",
            color=False,
        )
        self.assertIn("*  1. s1", sp)

        rp = render_rewind_picker([(1, "Hello"), (2, "Second prompt")], color=False)
        self.assertIn("1. Hello", rp)
        self.assertIn("2. Second prompt", rp)

        ref = render_refresher([("user", "Hi"), ("assistant", "Hello back")], color=False)
        self.assertIn("you: Hi", ref)
        self.assertIn("btr: Hello back", ref)

    def test_observer_respects_show_thinking_toggle(self) -> None:
        buf = io.StringIO()
        flag = {"on": True}
        obs = make_observer(stream=buf, color=False, get_show_thinking=lambda: flag["on"])

        obs("model_call", {"turn": 1, "reset": True})
        obs("assistant_thought", {"text": "Thinking step 1"})
        obs("tool_start", {"call": {"description": "Run tests", "command": "pytest"}})
        obs("tool_end", {"exit_code": 0, "duration_s": 0.4, "killed": False})
        obs("transcript_edit", {"items_before": 10, "items_after": 2, "bytes_before": 1000, "bytes_after": 200})
        obs("turn_done", {"meter": "[btr] turn 1 | context 500 tokens"})

        flag["on"] = False
        obs("assistant_thought", {"text": "Hidden thought"})

        out = buf.getvalue()
        self.assertIn("turn 1", out)
        self.assertIn("(reset)", out)
        self.assertIn("Thinking step 1", out)
        self.assertNotIn("Hidden thought", out)
        self.assertIn("✓ exit 0 (0.4s)", out)
        self.assertIn("-80%", out)


if __name__ == "__main__":
    unittest.main()
