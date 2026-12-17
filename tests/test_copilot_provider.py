"""Unit tests for bare CopilotProvider: runtime generation, shim resolution, JSON parsing, usage, resume & cleanup."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from btr.providers.base import extract_action_dict, parse_action_dict
from btr.providers.copilot import (
    CopilotProvider,
    ensure_copilot_runtime,
    resolve_copilot_command,
)


class _FakePopen:
    def __init__(self, stdout: str, stderr: str = "", rc: int = 0, usage_payload: dict | None = None, usage_file: Path | None = None) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = rc
        self._usage_payload = usage_payload
        self._usage_file = usage_file
        self.stdin_received = ""
        self.pid = 99999

    def poll(self):
        return self.returncode

    def communicate(self, input: str | None = None, timeout=None):
        self.stdin_received = input or ""
        if self._usage_file is not None and self._usage_payload is not None:
            self._usage_file.write_text(json.dumps(self._usage_payload), encoding="utf-8")
        return self._stdout, self._stderr


class TestCopilotProvider(unittest.TestCase):
    def test_ensure_copilot_runtime_writes_bare_agent_with_zero_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir, agent_path = ensure_copilot_runtime(Path(tmp), shell_name="pwsh")
            self.assertEqual(rdir, Path(tmp).resolve() / "copilot-runtime")
            self.assertTrue(agent_path.is_file())
            txt = agent_path.read_text(encoding="utf-8")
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
            # Case 1: npm-installed .cmd with sibling node + npm-loader.js -> invokes node directly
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

            # Case 2: plain .ps1 without loader -> invokes pwsh/powershell -NoProfile -File
            ps_dir = root / "ps_only"
            ps_dir.mkdir()
            ps1 = ps_dir / "copilot.ps1"
            ps1.write_text("Write-Output ok\n", encoding="utf-8")
            resolved_ps = resolve_copilot_command(str(ps1))
            self.assertEqual(resolved_ps[-3:], ["-NoProfile", "-File", str(ps1)])

    def test_extract_action_dict_handles_raw_fenced_embedded_and_plain(self) -> None:
        raw = '{"message": "hi", "tool_calls": [{"command": "dir", "description": "List files"}]}'
        msg, calls = parse_action_dict(extract_action_dict(raw) or {})
        self.assertEqual(msg, "hi")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].command, "dir")

        fenced = '```json\n{"message": "fenced ok", "tool_calls": []}\n```'
        self.assertEqual((extract_action_dict(fenced) or {}).get("message"), "fenced ok")

        embedded = 'Sure, here you go:\n{"message": "embedded", "tool_calls": []}\nDone.'
        self.assertEqual((extract_action_dict(embedded) or {}).get("message"), "embedded")

        self.assertIsNone(extract_action_dict("Just plain prose without any JSON."))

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

            def fake_popen(cmd, **kwargs):
                recorded_cmds.append(list(cmd))
                u_idx = cmd.index("--usage-output-file") + 1
                u_path = Path(cmd[u_idx])
                turn_idx["n"] += 1
                if turn_idx["n"] == 1:
                    sid = cmd[cmd.index("--session-id") + 1]
                    # Create fake session-state dir to test cleanup()
                    (cop_home / "session-state" / sid).mkdir(parents=True, exist_ok=True)
                    stdout = "\n".join([
                        json.dumps({"type": "session.start", "data": {"sessionId": sid}}),
                        json.dumps({
                            "type": "assistant.message",
                            "data": {
                                "model": "mai-code-2-flash",
                                "content": json.dumps({
                                    "message": "Listing directory.",
                                    "tool_calls": [{"command": "Get-ChildItem", "description": "List files"}],
                                }),
                                "reasoningText": "Check workspace contents first.",
                            },
                        }),
                        json.dumps({"type": "result", "sessionId": sid, "exitCode": 0}),
                    ])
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
                    stdout = "\n".join([
                        json.dumps({
                            "type": "assistant.message",
                            "data": {
                                "model": "mai-code-2-flash",
                                "content": json.dumps({"message": "All set.", "tool_calls": []}),
                            },
                        }),
                        json.dumps({"type": "result", "sessionId": sid, "exitCode": 0}),
                    ])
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

                p = _FakePopen(stdout=stdout, usage_payload=usage_payload, usage_file=u_path)
                orig_comm = p.communicate

                def wrapped_comm(input=None, timeout=None):
                    recorded_stdins.append(input or "")
                    return orig_comm(input=input, timeout=timeout)

                p.communicate = wrapped_comm  # type: ignore[method-assign]
                return p

            with mock.patch("btr.providers.copilot.subprocess.Popen", side_effect=fake_popen):
                items = [{"role": "user", "content": "List files"}]
                r1 = provider.step(items, session_header="[SESSION CONTEXT]\nsession_id: s1", reset=True)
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

                # Append assistant + tool result, advance synced_len after assistant
                items.append({"role": "assistant", "content": r1.text, "tool_calls": [r1.tool_calls[0].to_dict()]})
                provider.mark_synced(len(items))
                items.append({"role": "tool", "call_id": r1.tool_calls[0].id, "command": "Get-ChildItem", "exit_code": 0, "output": "a.py\n[exit 0]"})

                r2 = provider.step(items, session_header="[SESSION CONTEXT]\nsession_id: s1", reset=False)
                self.assertEqual(r2.text, "All set.")
                self.assertEqual(r2.tool_calls, [])
                self.assertEqual(r2.usage.input_tokens, 3800)
                self.assertEqual(r2.usage.cached_tokens, 3500)
                self.assertEqual(r2.usage.output_tokens, 20)
                self.assertEqual(r2.usage.thinking_tokens, 3)
                self.assertIn("--resume", recorded_cmds[1])
                # Delta stdin must NOT re-send [SESSION CONTEXT]
                self.assertNotIn("[SESSION CONTEXT]", recorded_stdins[1])
                self.assertIn("a.py", recorded_stdins[1])

            # Cleanup deletes the spawned ephemeral session-state directory
            sid = r1.provider_session_id
            self.assertTrue((cop_home / "session-state" / sid).is_dir())
            provider.cleanup()
            self.assertFalse((cop_home / "session-state" / sid).exists())


if __name__ == "__main__":
    unittest.main()
