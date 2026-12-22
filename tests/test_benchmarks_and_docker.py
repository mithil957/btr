"""Unit tests for Tier 2 benchmark runner/reporter, all 10 task oracles, DockerShellExecutor, and Harbor adapter."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks.harbor_adapter import BtrHarborAgent, HarborAgentContext
from benchmarks.report import (
    format_comparison_markdown,
    format_summary_markdown,
    load_results_jsonl,
    summarize_results,
)
from benchmarks.runner import _prepare_sandbox, _run_verifier_local, discover_tasks, run_benchmark

from btr.docker_shell import DockerShellExecutor
from btr.protocols import ShellExecutor as ShellExecutorProtocol
from btr.shell import ShellNotFoundError, build_shell_env
from btr.types import ShellContextPaths


class TestBenchmarksAndDockerShell(unittest.TestCase):
    def test_all_10_tasks_fail_untouched_and_pass_oracle(self) -> None:
        tasks = discover_tasks()
        self.assertEqual(len(tasks), 10)
        categories = {t.category for t in tasks}
        self.assertEqual(categories, {"bugfix", "long_horizon_recall", "toolbox", "recovery"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Untouched workspaces must NOT pass verification accidentally.
            for task in tasks:
                work_dir, _, _ = _prepare_sandbox(task, root / "untouched" / task.task_id)
                passed, _, _ = _run_verifier_local(task, work_dir)
                self.assertFalse(passed, msg=f"Task {task.task_id} unexpectedly passed before solving!")

            # Running the oracle harness must solve 10/10 tasks cleanly.
            out_jsonl = root / "oracle_results.jsonl"
            records, saved_path = run_benchmark(
                harness="oracle",
                tasks=tasks,
                trials=1,
                output_jsonl=out_jsonl,
                sandbox_base=root / "sb",
                quiet=True,
            )
            self.assertEqual(saved_path, out_jsonl)
            self.assertEqual(len(records), 10)
            self.assertTrue(all(r.passed for r in records), msg=[(r.task_id, r.verify_output) for r in records if not r.passed])

            loaded = load_results_jsonl(out_jsonl)
            self.assertEqual(len(loaded), 10)
            summary = summarize_results(loaded, label="oracle-test")
            self.assertEqual(summary.pass_at_1, 1.0)
            self.assertEqual(summary.pass_pow_k, 1.0)
            md = format_summary_markdown(summary)
            self.assertIn("100.0%", md)

    def test_report_pass_at_1_vs_pass_pow_k_and_comparison_markdown(self) -> None:
        run_a = [
            {
                "task_id": "t1",
                "category": "bugfix",
                "trial": 1,
                "passed": True,
                "wall_s": 10.0,
                "llm_wait_s": 8.0,
                "shell_exec_s": 2.0,
                "turns": 3,
                "tool_calls": 4,
                "input_tokens": 1000,
                "cached_tokens": 500,
                "output_tokens": 100,
                "thinking_tokens": 50,
                "transcript_edits": 0,
                "mem_invocations": 1,
                "toolbox_invocations": 0,
            },
            {
                "task_id": "t1",
                "category": "bugfix",
                "trial": 2,
                "passed": True,
                "wall_s": 12.0,
                "llm_wait_s": 10.0,
                "shell_exec_s": 2.0,
                "turns": 3,
                "tool_calls": 4,
                "input_tokens": 1000,
                "cached_tokens": 700,
                "output_tokens": 100,
                "thinking_tokens": 50,
            },
            {
                "task_id": "t2",
                "category": "recovery",
                "trial": 1,
                "passed": True,
                "wall_s": 15.0,
                "llm_wait_s": 12.0,
                "shell_exec_s": 3.0,
                "turns": 4,
                "tool_calls": 5,
                "input_tokens": 2000,
                "cached_tokens": 800,
                "output_tokens": 150,
                "thinking_tokens": 20,
            },
            {
                "task_id": "t2",
                "category": "recovery",
                "trial": 2,
                "passed": False,
                "wall_s": 20.0,
                "llm_wait_s": 17.0,
                "shell_exec_s": 3.0,
                "turns": 5,
                "tool_calls": 6,
                "input_tokens": 2000,
                "cached_tokens": 400,
                "output_tokens": 150,
                "thinking_tokens": 20,
            },
        ]
        sum_a = summarize_results(run_a, label="v0.1")
        # Both t1 and t2 passed trial 1 => pass@1 = 100%, but only t1 passed both trials => pass^2 = 50%!
        self.assertAlmostEqual(sum_a.pass_at_1, 1.0)
        self.assertAlmostEqual(sum_a.pass_pow_k, 0.5)
        self.assertAlmostEqual(sum_a.overall_pass_rate, 0.75)
        self.assertAlmostEqual(sum_a.cache_hit_rate, 2400 / 6000)
        self.assertEqual(sum_a.total_shell_exec_s, 10.0)
        self.assertEqual(sum_a.total_llm_wait_s, 47.0)

        run_b = [{**r, "passed": True, "shell_exec_s": 0.2} for r in run_a]
        sum_b = summarize_results(run_b, label="v0.2")
        self.assertAlmostEqual(sum_b.pass_pow_k, 1.0)
        diff_md = format_comparison_markdown(sum_a, sum_b)
        self.assertIn("`v0.1` vs `v0.2`", diff_md)
        self.assertIn("+50.0 pp", diff_md)
        # output_tokens (500) already includes thinking_tokens (140) — must not double-count as 640.
        self.assertIn("Output Tokens (incl. thinking) | 500 (140 think)", diff_md)
        self.assertNotIn("640", diff_md)

    def test_docker_shell_executor_path_mapping_validation_and_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            work = root / "work"
            home = root / "home"
            work.mkdir()
            home.mkdir()

            dsh = DockerShellExecutor(host_workdir=work, host_home=home, docker_bin="definitely-missing-docker-bin-xyz")
            self.assertIsInstance(dsh, ShellExecutorProtocol)
            with self.assertRaises(ShellNotFoundError):
                dsh.validate()

            ctx = dsh.context_paths(
                workdir=work,
                session_dir=home / "sessions" / "s1",
                memory_db=home / "memory.db",
            )
            self.assertEqual(
                ctx,
                ShellContextPaths(
                    workdir="/workspace",
                    session_dir="/btr_home/sessions/s1",
                    transcript_path="/btr_home/sessions/s1/transcript.json",
                    memory_db="/btr_home/memory.db",
                ),
            )
            self.assertEqual(dsh.map_path(work / "sub" / "file.py"), "/workspace/sub/file.py")
            self.assertEqual(dsh.map_path(Path("/unmounted/outside.txt")), "/unmounted/outside.txt")

            start_cmd = dsh._build_start_cmd()
            self.assertIn("--init", start_cmd)
            self.assertIn(f"{work}:/workspace", start_cmd)
            self.assertIn(f"{home}:/btr_home", start_cmd)
            self.assertTrue(any(arg.endswith(":/btr_src/btr:ro") for arg in start_cmd))

            # Verify build_shell_env exposes BTR_SESSION_ID and BTR_TRANSCRIPT alongside BTR_SESSION_DIR.
            env = build_shell_env(
                home=home,
                memory_db=home / "memory.db",
                session_dir=home / "sessions" / "s1",
                session_id="s1",
                transcript_path=home / "sessions" / "s1" / "transcript.json",
            )
            self.assertEqual(env["BTR_SESSION_ID"], "s1")
            self.assertEqual(env["BTR_TRANSCRIPT"], str(home / "sessions" / "s1" / "transcript.json"))

            exec_cmd = dsh._build_exec_cmd(
                container_id="cid-123",
                command="echo 'hi $USER'",
                guest_cwd="/workspace",
                guest_session_dir="/btr_home/sessions/s1",
                guest_session_id="s1",
                guest_transcript="/btr_home/sessions/s1/transcript.json",
                guest_memory_db="/btr_home/memory.db",
                guest_tool_path="/btr_home/bin",
                pgid_file="/tmp/.btr_pgid_test",
            )
            # Container PYTHONPATH is preserved/appended inside the launcher rather than overwritten via `-e`.
            self.assertNotIn("PYTHONPATH=/btr_src", exec_cmd)
            self.assertIn("pp_parts.append('/btr_src')", exec_cmd[-3])
            self.assertIn("BTR_PYTHON=python3", exec_cmd)
            self.assertIn("BTR_SESSION_ID=s1", exec_cmd)
            self.assertIn("BTR_TRANSCRIPT=/btr_home/sessions/s1/transcript.json", exec_cmd)
            self.assertIn("start_new_session=True", exec_cmd[-3])
            self.assertEqual(exec_cmd[-2:], ["/tmp/.btr_pgid_test", "echo 'hi $USER'"])

            # Verify cancel() triggers guest PGID kill when an exec is active.
            dsh._container_id = "cid-cancel"
            dsh._active_pgid_file = "/tmp/.btr_pgid_cancel"
            with mock.patch("btr.docker_shell.subprocess.Popen") as m_popen:
                dsh.cancel()
                m_popen.assert_called_once()
                kill_argv = m_popen.call_args.args[0]
                self.assertEqual(kill_argv[:3], ["definitely-missing-docker-bin-xyz", "exec", "cid-cancel"])
                self.assertEqual(kill_argv[-1], "/tmp/.btr_pgid_cancel")
            dsh._container_id = None
            dsh._active_pgid_file = None

            attached = DockerShellExecutor.attach("cid-ext", host_workdir=work, host_home=home)
            self.assertEqual(attached.container_id, "cid-ext")
            # Stopping an attached container must NOT call `docker rm`.
            with mock.patch("asyncio.create_subprocess_exec") as m_exec:
                asyncio.run(attached.stop())
                m_exec.assert_not_called()

    def test_harbor_adapter_in_container_mode_parses_json_and_writes_result(self) -> None:
        class _FakeExecResult:
            def __init__(self, stdout: str) -> None:
                self.stdout = stdout

        class _FakeHarborEnv:
            def __init__(self) -> None:
                self.commands: list[str] = []

            async def exec(self, command: str, cwd: str | None = None, timeout_sec: int | None = None) -> Any:
                self.commands.append(command)
                payload = {
                    "session_id": "s-harbor-1",
                    "status": "done",
                    "response": "Fixed!",
                    "turns": 2,
                    "tool_calls": 3,
                    "usage": {"input_tokens": 1200, "cached_tokens": 600, "output_tokens": 80},
                }
                return _FakeExecResult(json.dumps(payload))

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "logs"
            agent = BtrHarborAgent(logs_dir=logs_dir, model_name="gemini-4-hydrogen-low")
            self.assertEqual(agent.name(), "btr")
            env = _FakeHarborEnv()
            ctx = asyncio.run(agent.run("Fix the bug", env, HarborAgentContext()))
            self.assertEqual(ctx.n_input_tokens, 1200)
            self.assertEqual(ctx.n_cache_tokens, 600)
            self.assertEqual(ctx.n_output_tokens, 80)
            self.assertEqual(len(env.commands), 1)
            self.assertIn("btr --provider agy", env.commands[0])
            saved = json.loads((logs_dir / "btr_harbor_result.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["n_input_tokens"], 1200)
            self.assertEqual(asdict(ctx)["n_cache_tokens"], 600)

    def test_harbor_agents_arch_libc_cache_lookup_and_telemetry_extraction(self) -> None:
        from benchmarks import fetch_cache, harbor_agents
        from benchmarks.runner import prepare_isolated_agy_home

        # 1. Arch + libc platform key detection.
        self.assertEqual(harbor_agents._detect_platform_key("aarch64"), "linux_arm64")
        self.assertEqual(harbor_agents._detect_platform_key("arm64", is_musl=True), "linux_arm64_musl")
        self.assertEqual(harbor_agents._detect_platform_key("x86_64"), "linux_amd64")
        self.assertEqual(harbor_agents._detect_platform_key("amd64", is_musl=True), "linux_amd64_musl")
        with self.assertRaises(RuntimeError):
            harbor_agents._detect_platform_key("riscv64")

        # 2. JSON extraction & cache status inspection.
        self.assertEqual(
            harbor_agents._extract_last_json_object('log line\n{"status": "done", "turns": 3}\n'),
            {"status": "done", "turns": 3},
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            (cache / "agy" / "linux_arm64").mkdir(parents=True)
            (cache / "agy" / "linux_arm64" / "agy").write_bytes(b"agy-bin")
            (cache / "uv" / "linux_arm64").mkdir(parents=True)
            (cache / "uv" / "linux_arm64" / "uv").write_bytes(b"uv-bin")
            (cache / "wheels").mkdir(parents=True)
            (cache / "wheels" / "btr-0.3.0-py3-none-any.whl").write_bytes(b"whl")
            oauth = root / "oauth-token"
            oauth.write_text("fake-oauth", encoding="utf-8")

            st = fetch_cache.cache_status(cache)
            self.assertEqual(st["agy_platforms"], ["linux_arm64"])
            self.assertEqual(st["uv_platforms"], ["linux_arm64"])
            self.assertEqual(st["wheels"], ["btr-0.3.0-py3-none-any.whl"])

            # 3. Isolated host HOME helper copies ONLY oauth token and scrubs ANTIGRAVITY_* vars.
            iso_home = root / "iso_home"
            iso_env = prepare_isolated_agy_home(
                iso_home,
                oauth_token_path=oauth,
                base_env={"PATH": "/usr/bin", "ANTIGRAVITY_SESSION": "leak"},
            )
            self.assertEqual(iso_env["HOME"], str(iso_home.resolve()))
            self.assertNotIn("ANTIGRAVITY_SESSION", iso_env)
            self.assertTrue((iso_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token").is_file())

            # 4. Mocked Harbor BaseEnvironment exercises BtrLinuxAgyAgent & AgyNativeLinuxAgent setup + run telemetry.
            class _ExecRes:
                def __init__(self, stdout: str = "", stderr: str = "", return_code: int = 0) -> None:
                    self.stdout = stdout
                    self.stderr = stderr
                    self.return_code = return_code

            class _FakeEnv:
                def __init__(self, mode: str) -> None:
                    self.mode = mode
                    self.uploaded: list[tuple[str, str]] = []

                async def exec(self, command: str, timeout_sec: int = 60) -> _ExecRes:
                    if command.strip() == "uname -m":
                        return _ExecRes(stdout="aarch64\n")
                    if "ldd --version" in command:
                        return _ExecRes(stdout="ldd (Debian GLIBC 2.36)\n")
                    if self.mode == "btr" and "--provider agy" in command:
                        envelope = {
                            "session_id": "s-ext-1",
                            "status": "done",
                            "model": "gemini-4-neon-low",
                            "turns": 4,
                            "tool_calls": 6,
                            "transcript_edits": 1,
                            "duration_s": 12.3,
                            "usage": {
                                "input_tokens": 5000,
                                "cached_tokens": 2500,
                                "output_tokens": 300,
                                "thinking_tokens": 120,
                            },
                        }
                        return _ExecRes(stdout=json.dumps(envelope))
                    if self.mode == "agy" and "--output-format json" in command:
                        res_obj = {
                            "conversation_id": "conv-ext-1",
                            "status": "SUCCESS",
                            "usage": {
                                "input_tokens": 4000,
                                "cache_read_tokens": 8000,
                                "output_tokens": 350,
                                "thinking_tokens": 150,
                            },
                            "duration_seconds": 14.5,
                        }
                        return _ExecRes(stdout=json.dumps(res_obj))
                    return _ExecRes(stdout="ok\n")

                async def upload_file(self, src: Path, dst: str) -> None:
                    self.uploaded.append((str(src), dst))

                async def download_file(self, src: str, dst: Path) -> None:
                    if src.endswith("agy_transcript.jsonl"):
                        lines = [
                            json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "run"}, {"name": "read"}]}),
                            json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": []}),
                        ]
                        dst.write_text("\n".join(lines) + "\n", encoding="utf-8")

            with (
                mock.patch.object(harbor_agents, "AGY_CACHE_DIR", cache / "agy"),
                mock.patch.object(harbor_agents, "UV_CACHE_DIR", cache / "uv"),
                mock.patch.object(harbor_agents, "WHEELS_CACHE_DIR", cache / "wheels"),
                mock.patch.dict("os.environ", {"BTR_HARBOR_OAUTH_TOKEN": str(oauth)}),
            ):
                btr_agent = harbor_agents.BtrLinuxAgyAgent(logs_dir=root / "btr_logs", model_name="gemini-4-neon-low")
                btr_env = _FakeEnv("btr")
                btr_ctx = harbor_agents.AgentContext()
                asyncio.run(btr_agent.setup(btr_env))
                asyncio.run(btr_agent.run("Solve task", btr_env, btr_ctx))
                self.assertEqual(btr_ctx.n_input_tokens, 5000)
                self.assertEqual(btr_ctx.n_cache_tokens, 2500)
                self.assertEqual(btr_ctx.n_output_tokens, 300)
                self.assertEqual(btr_ctx.metadata["turns"], 4)
                self.assertEqual(btr_ctx.metadata["tool_calls"], 6)
                self.assertEqual(btr_ctx.metadata["transcript_edits"], 1)

                agy_agent = harbor_agents.AgyNativeLinuxAgent(logs_dir=root / "agy_logs", model_name="gemini-4-neon-low")
                agy_env = _FakeEnv("agy")
                agy_ctx = harbor_agents.AgentContext()
                asyncio.run(agy_agent.setup(agy_env))
                asyncio.run(agy_agent.run("Solve task", agy_env, agy_ctx))
                self.assertEqual(agy_ctx.n_input_tokens, 12000)  # 4000 uncached + 8000 cached
                self.assertEqual(agy_ctx.n_cache_tokens, 8000)
                self.assertEqual(agy_ctx.n_output_tokens, 350)
                self.assertEqual(agy_ctx.metadata["turns"], 2)
                self.assertEqual(agy_ctx.metadata["tool_calls"], 2)

    def test_export_harbor_job_reads_trial_results_and_btr_sqlite(self) -> None:
        import sqlite3

        from benchmarks.export_harbor import export_harbor_job

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job_dir = root / "tb2-sample-job"

            # Trial 1: btr with memory.db and btr_summary.json
            t1 = job_dir / "fix-vuln__abc1"
            (t1 / "agent").mkdir(parents=True)
            (t1 / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": "fix-vuln",
                        "trial_name": "fix-vuln__abc1",
                        "agent_info": {"name": "btr-linux-agy", "model_info": {"name": "gemini-4-neon-low"}},
                        "agent_result": {
                            "n_input_tokens": 10000,
                            "n_cache_tokens": 6000,
                            "n_output_tokens": 500,
                            "metadata": {
                                "harness": "btr",
                                "model": "gemini-4-neon-low",
                                "status": "done",
                                "wall_s": 25.0,
                                "turns": 5,
                                "tool_calls": 7,
                                "thinking_tokens": 200,
                                "transcript_edits": 1,
                            },
                        },
                        "verifier_result": {"rewards": {"reward": 1.0}},
                    }
                ),
                encoding="utf-8",
            )
            (t1 / "agent" / "btr_summary.json").write_text(
                json.dumps({"envelope": {"usage": {"last_context_tokens": 4200}}}),
                encoding="utf-8",
            )
            conn = sqlite3.connect(t1 / "agent" / "memory.db")
            conn.execute("CREATE TABLE events (source TEXT, event_type TEXT, payload_json TEXT)")
            conn.execute(
                "INSERT INTO events VALUES (?, ?, ?)",
                ("btr", "tool_result", json.dumps({"command": "ctx prune --summary s", "duration_s": 1.2, "exit_code": 0})),
            )
            conn.execute(
                "INSERT INTO events VALUES (?, ?, ?)",
                ("btr", "tool_result", json.dumps({"command": "mem query 'SELECT 1'", "duration_s": 0.8, "exit_code": 1, "killed": True})),
            )
            conn.commit()
            conn.close()

            # Trial 2: agy-native
            t2 = job_dir / "fix-vuln__def2"
            t2.mkdir(parents=True)
            (t2 / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": "fix-vuln",
                        "trial_name": "fix-vuln__def2",
                        "agent_info": {"name": "agy-native-linux", "model_info": {"name": "gemini-4-neon-low"}},
                        "agent_result": {
                            "n_input_tokens": 18000,
                            "n_cache_tokens": 12000,
                            "n_output_tokens": 700,
                            "metadata": {
                                "harness": "agy-native",
                                "model": "gemini-4-neon-low",
                                "status": "done",
                                "wall_s": 30.0,
                                "turns": 8,
                                "tool_calls": 11,
                                "thinking_tokens": 300,
                            },
                        },
                        "verifier_result": {"rewards": {"reward": 0.0}},
                    }
                ),
                encoding="utf-8",
            )

            out_jsonl = root / "out" / "exported.jsonl"
            recs = export_harbor_job(job_dir, suite="terminal-bench@2.0", out_jsonl=out_jsonl)
            self.assertEqual(len(recs), 2)
            lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 2)

            by_h = {r["harness"]: r for r in lines}
            self.assertTrue(by_h["btr"]["passed"])
            self.assertEqual(by_h["btr"]["uncached_input_tokens"], 4000)
            self.assertEqual(by_h["btr"]["cache_hit_rate"], 0.6)
            self.assertEqual(by_h["btr"]["last_context_tokens"], 4200)
            self.assertEqual(by_h["btr"]["shell_exec_s"], 2.0)
            self.assertEqual(by_h["btr"]["llm_wait_s"], 23.0)
            self.assertEqual(by_h["btr"]["mem_invocations"], 1)
            self.assertEqual(by_h["btr"]["ctx_invocations"], 1)
            self.assertEqual(by_h["btr"]["shell_timeouts"], 1)
            self.assertEqual(by_h["btr"]["shell_nonzero_exits"], 1)

            self.assertFalse(by_h["agy-native"]["passed"])
            self.assertEqual(by_h["agy-native"]["uncached_input_tokens"], 6000)
            self.assertIsNone(by_h["agy-native"]["shell_exec_s"])


if __name__ == "__main__":
    unittest.main()
