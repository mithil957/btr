"""Tests for compact Rich-backed Markdown renderer, startup banner, pickers, and event observer."""
from __future__ import annotations

import io
import unittest

from btr.events import (
    ModelCallEvent,
    ThoughtEvent,
    ToolEndEvent,
    ToolStartEvent,
    TranscriptEditEvent,
    TurnDoneEvent,
)
from btr.render import (
    make_event_renderer,
    render_banner,
    render_markdown,
    render_refresher,
    render_rewind_picker,
    render_session_picker,
    sanitize_markdown_text,
    sanitize_terminal_text,
    strip_ansi,
)
from btr.types import ToolCall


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

    def test_markdown_color_mode_formats_blocks_compactly_and_preserves_code(self) -> None:
        md = (
            "# Top Heading\n\n"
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
        # Compact H1/H2: left-aligned headings with no heavy Rich panel box around H1.
        self.assertTrue(plain.startswith("Top Heading"))
        self.assertNotIn("┏", plain)
        self.assertNotIn("┗", plain)
        self.assertIn("Summary", plain)
        self.assertIn("Important note with bold.", plain)
        self.assertIn("First item with foo_bar", plain)
        self.assertIn("https://example.com", plain)
        self.assertIn("Numbered step", plain)
        self.assertIn("Name", plain)
        self.assertIn("Status", plain)
        self.assertIn("mem", plain)
        self.assertIn("ok", plain)
        # Code block contents must NOT have Markdown bold stripped.
        self.assertIn("x = '**not_bold**'", plain)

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

    def test_event_renderer_respects_show_thinking_toggle(self) -> None:
        buf = io.StringIO()
        flag = {"on": True}
        render_ev = make_event_renderer(stream=buf, color=False, get_show_thinking=lambda: flag["on"])
        tc = ToolCall(id="c1", name="shell", command="pytest", description="Run tests")

        render_ev(ModelCallEvent(turn=1, reset=True))
        render_ev(ThoughtEvent(text="Thinking step 1"))
        render_ev(ToolStartEvent(index=1, call=tc, output_path="/tmp/t001_c1.txt"))
        render_ev(ToolEndEvent(index=1, call=tc, exit_code=0, duration_s=0.4, killed=False, output="ok"))
        render_ev(
            TranscriptEditEvent(
                when="mid_turn",
                items_before=10,
                items_after=2,
                tail_kept=0,
                bytes_before=1000,
                bytes_after=200,
            )
        )
        render_ev(TurnDoneEvent(turn=1, meter="[btr] turn 1 | context 500 tokens", tool_calls=1))

        flag["on"] = False
        render_ev(ThoughtEvent(text="Hidden thought"))

        out = buf.getvalue()
        self.assertIn("turn 1", out)
        self.assertIn("(reset)", out)
        self.assertIn("Thinking step 1", out)
        self.assertNotIn("Hidden thought", out)
        self.assertIn("✓ exit 0 (0.4s)", out)
        self.assertIn("-80%", out)

    def test_markdown_preserves_intraword_underscores_and_inline_code_dunders(self) -> None:
        cases = [
            "Inspect foo__bar__baz and src/btr/my_module.py",
            'Run `if __name__ == "__main__": pass` in `__init__.py`',
        ]
        for src in cases:
            rendered = render_markdown(src, color=True)
            plain = strip_ansi(rendered)
            self.assertIn("foo__bar__baz" if "foo__bar__baz" in src else '__name__ == "__main__"', plain)
            if "__init__.py" in src:
                self.assertIn("__init__.py", plain)

        bold_src = "This is **important note** and **strong**."
        bold_out = render_markdown(bold_src, color=True)
        self.assertEqual(strip_ansi(bold_out), "This is important note and strong.")
        self.assertIn("\x1b[1mimportant note\x1b[0m", bold_out)
        self.assertIn("\x1b[1mstrong\x1b[0m", bold_out)

    def test_markdown_strips_untrusted_osc_csi_escapes_preserving_structure(self) -> None:
        raw = "Normal text with \x1b]52;c;ZXZpbA==\x07 OSC and \x1b[31mred\x1b[0m\n\n- **bold**\x00 item"
        out_color = render_markdown(raw, color=True)
        self.assertNotIn("\x1b]52", out_color)
        self.assertNotIn("\x07", out_color)
        self.assertNotIn("ZXZpbA==", out_color)
        self.assertNotIn("\x00", out_color)
        self.assertIn("\x1b[1mbold\x1b[0m", out_color)
        plain = strip_ansi(out_color)
        self.assertIn("Normal text with  OSC and red", plain)
        self.assertIn("bold item", plain)

        out_plain = render_markdown(raw, color=False)
        self.assertEqual(out_plain, sanitize_markdown_text(raw))
        self.assertNotIn("\x1b", out_plain)
        self.assertNotIn("\x07", out_plain)
        self.assertIn("- **bold** item", out_plain)

    def test_markdown_table_handles_escaped_pipes_and_wide_chars(self) -> None:
        md = (
            "| Expr | Status | Label |\n"
            "| --- | --- | --- |\n"
            "| `a \\| b` | ok | 日本語 |\n"
            "| x \\| y | fine | ASCII |\n"
        )
        out = render_markdown(md, color=True, width=80)
        plain = strip_ansi(out)
        self.assertIn("a | b", plain)
        self.assertIn("x | y", plain)
        self.assertIn("日本語", plain)
        self.assertIn("fine", plain)

    def test_markdown_nested_styles_preserve_outer_heading_and_blockquote(self) -> None:
        h2 = render_markdown("## Hello `world` after", color=True)
        self.assertEqual(strip_ansi(h2), "Hello world after")
        # Both before and after inline code retain bold+cyan heading styling.
        self.assertIn("after", h2)
        self.assertIn("\x1b[1;", h2)

        bq = render_markdown("> Note **bold** and `code` after", color=True)
        plain_bq = strip_ansi(bq)
        self.assertIn("Note bold and code after", plain_bq)
        self.assertIn("\x1b[", bq)

    def test_sanitize_terminal_escapes_in_untrusted_labels(self) -> None:
        malicious = "Title \x1b]0;PWNED\x07\x1b[31mRED\x1b[0m\r\nNext"
        clean = sanitize_terminal_text(malicious)
        self.assertNotIn("\x1b", clean)
        self.assertNotIn("\x07", clean)
        self.assertNotIn("PWNED", clean)
        self.assertIn("Title", clean)
        self.assertIn("RED", clean)

        banner = render_banner(session_id="s1", title=malicious, workdir="/tmp/\x1b]2;bad\x07dir", color=False)
        self.assertNotIn("\x1b", banner)
        self.assertNotIn("\x07", banner)
        self.assertNotIn("PWNED", banner)

        buf = io.StringIO()
        render_ev = make_event_renderer(stream=buf, color=False)
        render_ev(
            ToolStartEvent(
                index=1,
                call=ToolCall(id="c1", name="shell", command="echo", description=malicious),
                output_path="",
            )
        )
        self.assertNotIn("\x1b", buf.getvalue())
        self.assertNotIn("\x07", buf.getvalue())
        self.assertNotIn("PWNED", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
