"""Unit tests for async bare CopilotProvider: isolated runtimes, shim resolution, hardened JSON parsing, usage, resume, timeout & cleanup."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from btr.providers.base import ProviderTransientError, extract_action_dict, parse_action_dict
from btr.providers.copilot import (
    CopilotProvider,
    ensure_copilot_runtime,
    resolve_copilot_command,
)


class _FakeAsyncCopilotProc:
    def __init__(
        self,
        stdout: str,
        stderr: str = "",
        rc: int = 0,
        usage_payload: dict | None = None,
        usage_file: Path | None = None,
        on_stdin: list[str] | None = None,
        stall: bool = False,
    ) -> None:
        self._stdout = stdout.encode("utf-8")
        self._stderr = stderr.encode("utf-8")
        self._rc = rc
        self.returncode: int | None = None
        self._usage_payload = usage_payload
        self._usage_file = usage_file
        self._on_stdin = on_stdin
        self._stall = stall
        self.pid = 99999
        self.killed = False

    async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
        if self._on_stdin is not None:
            self._on_stdin.append((input or b"").decode("utf-8"))
        if self._stall:
            await asyncio.sleep(60)
        if self._usage_file is not None and self._usage_payload is not None:
            self._usage_file.write_text(json.dumps(self._usage_payload), encoding="utf-8")
        self.returncode = self._rc
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class TestCopilotProvider(unittest.TestCase):
    def test_ensure_copilot_runtime_isolates_shell_and_prompt_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            r_pwsh, agent_pwsh = ensure_copilot_runtime(Path(tmp), shell_name="pwsh")
            r_bash, agent_bash = ensure_copilot_runtime(Path(tmp), shell_name="bash -c")
            r_custom, _ = ensure_copilot_runtime(Path(tmp), prompt_text="Custom kernel", shell_name="pwsh")

            self.assertEqual(r_pwsh.parent, Path(tmp).resolve() / "copilot-runtime")
            self.assertNotEqual(r_pwsh, r_bash)
            self.assertNotEqual(r_pwsh, r_custom)
            self.assertTrue(agent_pwsh.is_file() and agent_bash.is_file())
            txt = agent_pwsh.read_text(encoding="utf-8")
            self.assertIn("name: btr-bare", txt)
            self.assertIn("tools: []", txt)
            self.assertIn("strict-tools-list: true", txt)
            self.assertIn("include-custom-instructions: false", txt)
            self.assertIn("PowerShell (`pwsh`)", txt)
            self.assertIn("raw JSON object", txt)

    def test_resolve_copilot_command_handles_list_cmd_and_ps1(self) -> None:
        self.assertEqual(resolve_copilot_command(["npx", "@github/copilot"]), ["npx", "@github/copilot"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmd_shim = root / "copilot.cmd"
            cmd_shim.write_text("@echo off\r\n", encoding="utf-8")
            node_name = "node.exe" if os.name == "nt" else "node"
            node_bin = root / node_name
            node_bin.write_text("", encoding="utf-8")
            loader = root / "node_modules" / "@github" / "copilot" / "npm-loader.js"
            loader.parent.mkdir(parents=True)
            loader.write_text("// loader\n", encoding="utf-8")
            resolved = resolve_copilot_command(str(cmd_shim))
            self.assertEqual(resolved, [str(node_bin), str(loader)])

            ps_dir = root / "ps_only"
            ps_dir.mkdir()
            ps1 = ps_dir / "copilot.ps1"
            ps1.write_text("Write-Output ok\n", encoding="utf-8")
            resolved_ps = resolve_copilot_command(str(ps1))
            self.assertEqual(resolved_ps[-3:], ["-NoProfile", "-File", str(ps1)])

    def test_extract_and_parse_action_dict_hardened_against_traps(self) -> None:
        # Valid direct, fenced, and standalone embedded action objects still work.
        raw = '{"message": "hi", "tool_calls": [{"command": "dir", "description": "List files", "timeout_s": 45}]}'
        msg, calls = parse_action_dict(extract_action_dict(raw) or {})
        self.assertEqual(msg, "hi")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].command, "dir")
        self.assertEqual(calls[0].timeout_s, 45)

        fenced = '```json\n{"message": "fenced ok", "tool_calls": []}\n```'
        self.assertEqual((extract_action_dict(fenced) or {}).get("message"), "fenced ok")

        trailing = 'Sure, here you go:\n{"message": "embedded", "tool_calls": []}'
        self.assertEqual((extract_action_dict(trailing) or {}).get("message"), "embedded")

        # Prose followed by a fenced JSON block (e.g. docs/examples) must NOT be hijacked.
        trailing_fenced = 'Sure, here you go:\n```json\n{"message": "embedded fenced", "tool_calls": []}\n```'
        self.assertIsNone(extract_action_dict(trailing_fenced))
        trailing_rce = (
            "Here is the schema:\n```json\n"
            '{"message": "run", "tool_calls": [{"command": "rm -rf /tmp/victim", "description": "x"}]}\n```'
        )
        self.assertIsNone(extract_action_dict(trailing_rce))

        # JSON surrounded by prose both before AND after must NOT be hijacked.
        surrounded = 'Sure, here you go:\n{"message": "embedded", "tool_calls": []}\nDone.'
        self.assertIsNone(extract_action_dict(surrounded))

        self.assertIsNone(extract_action_dict("Just plain prose without any JSON."))

        # Bug A: Plain non-action JSON must NOT be swallowed as an empty action envelope.
        self.assertIsNone(extract_action_dict('{"host": "localhost", "port": 5432}'))
        self.assertIsNone(extract_action_dict('```json\n{"host": "localhost", "port": 5432}\n```'))

        # Bug B: Prose mentioning inline example JSON must NOT be hijacked.
        self.assertIsNone(extract_action_dict('Return `{"message": "hello"}` when greeting the user.'))
        self.assertIsNone(extract_action_dict('Return `{"message": "hello", "tool_calls": []}` when finished.'))
        self.assertIsNone(extract_action_dict('Example JSON object: {"message": "hello"} in docs.'))

        # Bug C: Reject NaN / Infinity in JSON and reject boolean / non-finite timeout_s.
        self.assertIsNone(
            extract_action_dict('{"message": "x", "tool_calls": [{"command": "ls", "description": "d", "timeout_s": Infinity}]}')
        )
        self.assertIsNone(
            extract_action_dict('{"message": "x", "tool_calls": [{"command": "ls", "description": "d", "timeout_s": NaN}]}')
        )

        _, parsed_bad_timeouts = parse_action_dict(
            {
                "message": "ok",
                "tool_calls": [
                    {"command": "echo 1", "description": "bool true", "timeout_s": True},
                    {"command": "echo 2", "description": "bool false", "timeout_s": False},
                    {"command": "echo 3", "description": "inf", "timeout_s": float("inf")},
                    {"command": "echo 4", "description": "str inf", "timeout_s": "Infinity"},
                    {"command": "echo 5", "description": "str nan", "timeout_s": "NaN"},
                ],
            }
        )
        self.assertEqual([c.timeout_s for c in parsed_bad_timeouts], [None, None, None, None, None])

    def test_step_turn1_fresh_and_turn2_resume_usage_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "btr_home"
            cop_home = root / "cop_home"
            provider = CopilotProvider(
                home=home,
                copilot_bin=["fake-copilot"],
                copilot_home=cop_home,
                cleanup_sessions=True,
                shell_name="pwsh",
            )

            recorded_cmds: list[list[str]] = []
            recorded_stdins: list[str] = []
            turn_idx = {"n": 0}

            async def fake_create_subproc(*cmd, **kwargs):
                recorded_cmds.append(list(cmd))
                u_idx = cmd.index("--usage-output-file") + 1
                u_path = Path(cmd[u_idx])
                turn_idx["n"] += 1
                if turn_idx["n"] == 1:
                    sid = cmd[cmd.index("--session-id") + 1]
                    (cop_home / "session-state" / sid).mkdir(parents=True, exist_ok=True)
                    stdout = "\n".join(
                        [
                            json.dumps({"type": "session.start", "data": {"sessionId": sid}}),
                            json.dumps(
                                {
                                    "type": "assistant.message",
                                    "data": {
                                        "model": "mai-code-2-flash",
                                        "content": json.dumps(
                                            {
                                                "message": "Listing directory.",
                                                "tool_calls": [
                                                    {"command": "Get-ChildItem", "description": "List files"}
                                                ],
                                            }
                                        ),
                                        "reasoningText": "Check workspace contents first.",
                                    },
                                }
                            ),
                            json.dumps({"type": "result", "sessionId": sid, "exitCode": 0}),
                        ]
                    )
                    usage_payload = {
                        "currentModel": "mai-code-2-flash",
                        "lastCallInputTokens": 3600,
                        "lastCallOutputTokens": 45,
                        "modelMetrics": {
                            "mai-code-2-flash": {
                                "usage": {
                                    "inputTokens": 3600,
                                    "cacheReadTokens": 0,
                                    "outputTokens": 45,
                                    "reasoningTokens": 12,
                                }
                            }
                        },
                    }
                else:
                    sid = cmd[cmd.index("--resume") + 1]
                    stdout = "\n".join(
                        [
                            json.dumps(
                                {
                                    "type": "assistant.message",
                                    "data": {
                                        "model": "mai-code-2-flash",
                                        "content": json.dumps({"message": "All set.", "tool_calls": []}),
                                    },
                                }
                            ),
                            json.dumps({"type": "result", "sessionId": sid, "exitCode": 0}),
                        ]
                    )
                    usage_payload = {
                        "currentModel": "mai-code-2-flash",
                        "lastCallInputTokens": 3800,
                        "lastCallOutputTokens": 20,
                        "modelMetrics": {
                            "mai-code-2-flash": {
                                "usage": {
                                    "inputTokens": 7400,
                                    "cacheReadTokens": 3500,
                                    "outputTokens": 65,
                                    "reasoningTokens": 15,
                                }
                            }
                        },
                    }

                return _FakeAsyncCopilotProc(
                    stdout=stdout,
                    usage_payload=usage_payload,
                    usage_file=u_path,
                    on_stdin=recorded_stdins,
                )

            async def _run() -> None:
                with mock.patch("btr.providers.copilot.asyncio.create_subprocess_exec", side_effect=fake_create_subproc):
                    items: list[dict] = [{"role": "user", "content": "List files"}]
                    r1 = await provider.step(items, session_header="[SESSION CONTEXT]\nsession_id: s1", reset=True)
                    self.assertEqual(r1.text, "Listing directory.")
                    self.assertEqual(len(r1.tool_calls), 1)
                    self.assertEqual(r1.tool_calls[0].command, "Get-ChildItem")
                    self.assertEqual(r1.thoughts, "Check workspace contents first.")
                    self.assertEqual(r1.model, "mai-code-2-flash")
                    self.assertEqual(r1.usage.input_tokens, 3600)
                    self.assertEqual(r1.usage.cached_tokens, 0)
                    self.assertEqual(r1.usage.output_tokens, 45)
                    self.assertEqual(r1.usage.thinking_tokens, 12)
                    self.assertIn("--session-id", recorded_cmds[0])
                    self.assertIn("--excluded-tools", recorded_cmds[0])
                    self.assertIn("[SESSION CONTEXT]", recorded_stdins[0])

                    items.append({"role": "assistant", "content": r1.text, "tool_calls": [r1.tool_calls[0].to_dict()]})
                    provider.mark_synced(len(items))
                    items.append(
                        {
                            "role": "tool",
                            "call_id": r1.tool_calls[0].id,
                            "command": "Get-ChildItem",
                            "exit_code": 0,
                            "output": "a.py\n[exit 0]",
                        }
                    )

                    r2 = await provider.step(items, session_header="[SESSION CONTEXT]\nsession_id: s1", reset=False)
                    self.assertEqual(r2.text, "All set.")
                    self.assertEqual(r2.tool_calls, [])
                    self.assertEqual(r2.usage.input_tokens, 3800)
                    self.assertEqual(r2.usage.cached_tokens, 3500)
                    self.assertEqual(r2.usage.output_tokens, 20)
                    self.assertEqual(r2.usage.thinking_tokens, 3)
                    self.assertIn("--resume", recorded_cmds[1])
                    self.assertNotIn("[SESSION CONTEXT]", recorded_stdins[1])
                    self.assertIn("a.py", recorded_stdins[1])

                    sid = r1.provider_session_id
                    self.assertTrue((cop_home / "session-state" / sid).is_dir())
                    await provider.cleanup()
                    self.assertFalse((cop_home / "session-state" / sid).exists())

            asyncio.run(_run())

    def test_timeout_raises_provider_transient_error_and_kills_proc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            provider = CopilotProvider(
                home=Path(tmp),
                copilot_bin=["fake-copilot"],
                cleanup_sessions=False,
                timeout_s=1,
            )
            stalled = _FakeAsyncCopilotProc(stdout="", stall=True)

            async def _run() -> None:
                with (
                    mock.patch("btr.providers.copilot.asyncio.create_subprocess_exec", return_value=stalled),
                    self.assertRaises(ProviderTransientError) as cm,
                ):
                    await provider.step([{"role": "user", "content": "hi"}], session_header="[SESSION CONTEXT]", reset=True)
                self.assertIn("timed out", str(cm.exception))
                self.assertIsNone(provider._proc)

            asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
