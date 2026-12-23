"""Tier 2 Harbor-shaped micro-benchmark runner for `btr` (`v0.2`), `btr-cli` (`v0.1`/wheel), native `agy`, and `oracle`."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from btr import __version__
from btr.config import Config, ensure_home
from btr.docker_shell import DockerShellExecutor
from btr.engine import TurnEngine
from btr.events import (
    HarnessEvent,
    ModelCallEvent,
    ProgressEvent,
    RunFinishedEvent,
    StreamResetEvent,
    TextDeltaEvent,
    ThoughtDeltaEvent,
    ThoughtEvent,
    ToolEndEvent,
    ToolStartEvent,
    TranscriptEditErrorEvent,
    TranscriptEditEvent,
    TranscriptRollbackEvent,
    TurnDoneEvent,
)
from btr.memory import utc_now_iso
from btr.protocols import Provider, ShellExecutor
from btr.providers.agy import extract_usage_from_steps
from btr.registry import create_provider, create_shell
from btr.session import SessionStore
from btr.toolbox import ensure_builtin_shims

from .report import format_summary_markdown, summarize_results

__all__ = [
    "BenchmarkTask",
    "TrialRecord",
    "discover_tasks",
    "run_benchmark",
]

DEFAULT_TASKS_DIR = Path(__file__).resolve().parent / "tasks"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_SANDBOX_DIR = Path(__file__).resolve().parent / ".sandbox"

_MEM_CMD_RE = re.compile(r"(?:^|[;&|(\s`])mem(?:\s|$)")
_TOOLBOX_CMD_RE = re.compile(r"(?:^|[;&|(\s`])toolbox(?:\s|$)")


@dataclass(slots=True, frozen=True, kw_only=True)
class BenchmarkTask:
    """Discovered Harbor-shaped task specification."""

    task_id: str
    category: str
    title: str
    task_dir: Path
    instruction: str
    workspace_dir: Path
    verify_script: Path
    oracle_script: Path | None
    home_seed_dir: Path | None
    timeout_s: int = 120
    max_turns: int = 12
    tags: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True, kw_only=True)
class TrialRecord:
    """Single task trial record persisted to JSONL benchmark logs."""

    run_id: str
    timestamp: str
    harness: str
    harness_label: str
    harness_version: str
    shell_backend: str
    model: str
    task_id: str
    category: str
    trial: int
    passed: bool
    status: str
    verify_exit_code: int
    verify_output: str
    wall_s: float
    llm_wait_s: float
    shell_exec_s: float
    turns: int
    model_calls: int
    tool_calls: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    thinking_tokens: int
    cache_hit_rate: float
    transcript_edits: int
    transcript_edit_errors: int
    transcript_rollbacks: int
    mem_invocations: int
    toolbox_invocations: int
    shell_timeouts: int
    shell_nonzero_exits: int
    shell_recovered_exits: int
    trajectory_path: str = ""
    error: str = ""


def discover_tasks(
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    *,
    only: set[str] | None = None,
    categories: set[str] | None = None,
) -> list[BenchmarkTask]:
    """Discover all Harbor-shaped task directories under *tasks_dir*."""
    tasks: list[BenchmarkTask] = []
    if not tasks_dir.is_dir():
        return tasks
    for child in sorted(tasks_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        toml_path = child / "task.toml"
        instr_path = child / "instruction.md"
        verify_path = child / "tests" / "test_verify.py"
        if not (toml_path.is_file() and instr_path.is_file() and verify_path.is_file()):
            continue
        raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        raw_task = raw.get("task")
        meta: dict[str, Any] = raw_task if isinstance(raw_task, dict) else raw
        tid = str(meta.get("id") or child.name)
        cat = str(meta.get("category") or "general")
        if only and tid not in only:
            continue
        if categories and cat not in categories:
            continue
        oracle = child / "reference" / "oracle.sh"
        home_seed = child / "home_seed"
        tasks.append(
            BenchmarkTask(
                task_id=tid,
                category=cat,
                title=str(meta.get("title") or tid),
                task_dir=child.resolve(),
                instruction=instr_path.read_text(encoding="utf-8").strip(),
                workspace_dir=(child / "workspace").resolve(),
                verify_script=verify_path.resolve(),
                oracle_script=oracle.resolve() if oracle.is_file() else None,
                home_seed_dir=home_seed.resolve() if home_seed.is_dir() else None,
                timeout_s=int(meta.get("timeout_s") or 120),
                max_turns=int(meta.get("max_turns") or 12),
                tags=tuple(str(t) for t in (meta.get("tags") or ())),
            )
        )
    return tasks


def _prepare_sandbox(task: BenchmarkTask, sandbox_root: Path) -> tuple[Path, Path, list[Path]]:
    """Copy task workspace and optional home_seed into a clean isolated sandbox directory."""
    if sandbox_root.exists():
        shutil.rmtree(sandbox_root, ignore_errors=True)
    sandbox_root.mkdir(parents=True, exist_ok=True)
    work_dir = sandbox_root / "workspace"
    home_dir = sandbox_root / "home"

    if task.workspace_dir.is_dir():
        shutil.copytree(task.workspace_dir, work_dir)
    else:
        work_dir.mkdir(parents=True, exist_ok=True)

    ensure_home(home_dir)
    extra_bins: list[Path] = []
    if task.home_seed_dir is not None and task.home_seed_dir.is_dir():
        for src in task.home_seed_dir.rglob("*"):
            rel = src.relative_to(task.home_seed_dir)
            dst = home_dir / rel
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        tools_dir = home_dir / "tools"
        if tools_dir.is_dir():
            for td in sorted(tools_dir.iterdir()):
                if td.is_dir():
                    extra_bins.append(td.resolve())
                    if (td / "bin").is_dir():
                        extra_bins.append((td / "bin").resolve())
    ensure_builtin_shims(home_dir)
    return work_dir, home_dir, extra_bins


def _run_verifier_local(task: BenchmarkTask, work_dir: Path) -> tuple[bool, int, str]:
    env = dict(os.environ)
    env["BENCH_WORKSPACE"] = str(work_dir)
    proc = subprocess.run(
        [sys.executable, str(task.verify_script)],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, proc.returncode, output[-2000:]


async def _run_verifier_docker(task: BenchmarkTask, shell: DockerShellExecutor, work_dir: Path) -> tuple[bool, int, str]:
    """Run hidden verifier inside the same container via stdin (agent never sees verify script on disk)."""
    cid = shell.container_id
    if cid is None:
        return _run_verifier_local(task, work_dir)
    script_bytes = task.verify_script.read_bytes()
    proc = await asyncio.create_subprocess_exec(
        shell.docker_bin,
        "exec",
        "-i",
        "-w",
        shell.guest_workdir,
        "-e",
        f"BENCH_WORKSPACE={shell.guest_workdir}",
        cid,
        shell.guest_python,
        "-",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        async with asyncio.timeout(30.0):
            out_b, _ = await proc.communicate(input=script_bytes)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return False, -1, "verifier timed out inside container"
    rc = proc.returncode if proc.returncode is not None else -1
    return rc == 0, rc, out_b.decode("utf-8", errors="replace").strip()[-2000:]


def _event_to_json_dict(ev: HarnessEvent, elapsed_s: float) -> dict[str, Any]:
    base: dict[str, Any] = {"t_s": round(elapsed_s, 3), "event": type(ev).__name__}
    match ev:
        case ModelCallEvent(turn=turn, reset=reset):
            return {**base, "turn": turn, "reset": reset}
        case ThoughtDeltaEvent(text=text):
            return {**base, "text": text[:400]}
        case ThoughtEvent(text=text):
            return {**base, "text": text[:800]}
        case TextDeltaEvent(text=text):
            return {**base, "text": text[:400]}
        case StreamResetEvent(reason=reason):
            return {**base, "reason": reason[:400]}
        case ProgressEvent(text=text):
            return {**base, "text": text[:800]}
        case ToolStartEvent(index=idx, call=call, output_path=opath):
            return {**base, "index": idx, "call": call.to_dict(), "output_path": opath}
        case ToolEndEvent(index=idx, call=call, exit_code=rc, duration_s=dur, killed=killed, output=out):
            return {
                **base,
                "index": idx,
                "call_id": call.id,
                "command": call.command,
                "exit_code": rc,
                "duration_s": round(dur, 4),
                "killed": killed,
                "output_chars": len(out),
            }
        case TranscriptEditEvent(when=w, items_before=ib, items_after=ia, bytes_before=bb, bytes_after=ba):
            return {**base, "when": w, "items_before": ib, "items_after": ia, "bytes_before": bb, "bytes_after": ba}
        case TranscriptEditErrorEvent(when=w, error=err, rejected_path=rp):
            return {**base, "when": w, "error": err, "rejected_path": rp}
        case TranscriptRollbackEvent(error=err):
            return {**base, "error": err}
        case TurnDoneEvent(turn=turn, meter=meter, tool_calls=tc, usage=u):
            return {**base, "turn": turn, "meter": meter, "tool_calls": tc, "usage": asdict(u)}
        case RunFinishedEvent(status=st, response=resp, turns=turns, tool_calls=tc, transcript_edits=edits):
            return {
                **base,
                "status": st,
                "response": resp[:1000],
                "turns": turns,
                "tool_calls": tc,
                "transcript_edits": edits,
            }


def _count_cmd_telemetry(commands: list[tuple[str, int, bool]]) -> dict[str, int]:
    mem_n = 0
    tb_n = 0
    timeouts = 0
    nonzero = 0
    recovered = 0
    had_failure = False
    for cmd, rc, killed in commands:
        if _MEM_CMD_RE.search(cmd):
            mem_n += 1
        if _TOOLBOX_CMD_RE.search(cmd):
            tb_n += 1
        if killed:
            timeouts += 1
            nonzero += 1
            had_failure = True
        elif rc != 0:
            nonzero += 1
            had_failure = True
        elif had_failure:
            recovered += 1
            had_failure = False
    return {
        "mem_invocations": mem_n,
        "toolbox_invocations": tb_n,
        "shell_timeouts": timeouts,
        "shell_nonzero_exits": nonzero,
        "shell_recovered_exits": recovered,
    }


def _run_oracle_trial(
    task: BenchmarkTask,
    *,
    run_id: str,
    trial: int,
    sandbox_root: Path,
) -> TrialRecord:
    work_dir, home_dir, extra_bins = _prepare_sandbox(task, sandbox_root)
    t0 = time.monotonic()
    env = dict(os.environ)
    env["BTR_HOME"] = str(home_dir)
    env["BTR_PYTHON"] = sys.executable
    path_parts = [str(p) for p in extra_bins] + [str(home_dir / "bin"), env.get("PATH", "")]
    env["PATH"] = os.pathsep.join(p for p in path_parts if p)

    err_msg = ""
    status = "done"
    if task.oracle_script is None:
        status = "error"
        err_msg = "no reference/oracle.sh present"
    else:
        proc = subprocess.run(
            ["bash", str(task.oracle_script)],
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=task.timeout_s,
        )
        if proc.returncode != 0:
            status = "error"
            err_msg = (proc.stderr or proc.stdout).strip()[-500:]
    wall = time.monotonic() - t0
    passed, v_rc, v_out = _run_verifier_local(task, work_dir)
    return TrialRecord(
        run_id=run_id,
        timestamp=utc_now_iso(),
        harness="oracle",
        harness_label="oracle",
        harness_version="ref",
        shell_backend="local",
        model="oracle",
        task_id=task.task_id,
        category=task.category,
        trial=trial,
        passed=passed,
        status=status,
        verify_exit_code=v_rc,
        verify_output=v_out,
        wall_s=round(wall, 3),
        llm_wait_s=0.0,
        shell_exec_s=round(wall, 3),
        turns=1,
        model_calls=0,
        tool_calls=1,
        input_tokens=0,
        cached_tokens=0,
        output_tokens=0,
        thinking_tokens=0,
        cache_hit_rate=0.0,
        transcript_edits=0,
        transcript_edit_errors=0,
        transcript_rollbacks=0,
        mem_invocations=0,
        toolbox_invocations=0,
        shell_timeouts=0,
        shell_nonzero_exits=0 if status == "done" else 1,
        shell_recovered_exits=0,
        error=err_msg,
    )


async def _run_btr_v02_trial(
    task: BenchmarkTask,
    *,
    run_id: str,
    trial: int,
    sandbox_root: Path,
    model: str | None,
    provider_name: str,
    shell_backend: str,
    docker_image: str,
    traj_dir: Path,
    harness_label: str,
    cleanup_sessions: bool = True,
    provider_override: Provider | None = None,
) -> TrialRecord:
    work_dir, home_dir, _ = _prepare_sandbox(task, sandbox_root)
    store = SessionStore(home_dir)
    cfg = Config(
        workdir=str(work_dir),
        model=model,
        max_turns=task.max_turns,
        provider_timeout_s=max(30, task.timeout_s),
        shell_timeout_s=min(45, max(10, task.timeout_s // 2)),
        cleanup_sessions=cleanup_sessions,
    )

    docker_shell: DockerShellExecutor | None = None
    shell: ShellExecutor
    if shell_backend == "docker":
        docker_shell = DockerShellExecutor(host_workdir=work_dir, host_home=home_dir, image=docker_image)
        await docker_shell.start()
        shell = docker_shell
    else:
        shell = create_shell("bash", validate=True)

    provider = (
        provider_override
        if provider_override is not None
        else create_provider(provider_name, home=home_dir, config=cfg, shell_name=shell.shell_name)
    )

    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_path = traj_dir / f"{task.task_id}_t{trial}.jsonl"
    traj_records: list[dict[str, Any]] = []

    t0 = time.monotonic()
    llm_wait_s = 0.0
    shell_exec_s = 0.0
    call_started_at: float | None = None
    edit_errors = 0
    rollbacks = 0
    commands_log: list[tuple[str, int, bool]] = []
    status = "error"
    err_msg = ""
    turns = 0
    model_calls = 0
    tool_calls = 0
    in_tok = cached_tok = out_tok = think_tok = edits = 0
    resolved_model = model or ""

    try:
        with store.create(cfg, provider=provider.name, shell=shell.shell_name) as session:
            engine = TurnEngine(session=session, provider=provider, shell=shell)
            try:
                async with asyncio.timeout(task.timeout_s):
                    async for ev in engine.run_turn(task.instruction):
                        now = time.monotonic()
                        traj_records.append(_event_to_json_dict(ev, now - t0))
                        match ev:
                            case ModelCallEvent():
                                call_started_at = now
                            case ThoughtEvent() | ProgressEvent() | ToolStartEvent() | TurnDoneEvent():
                                if call_started_at is not None:
                                    llm_wait_s += now - call_started_at
                                    call_started_at = None
                                if isinstance(ev, ToolStartEvent):
                                    pass
                            case ToolEndEvent(call=call, exit_code=rc, duration_s=dur, killed=killed):
                                shell_exec_s += dur
                                commands_log.append((call.command, rc, killed))
                            case TranscriptEditErrorEvent():
                                edit_errors += 1
                            case TranscriptRollbackEvent():
                                rollbacks += 1
                            case RunFinishedEvent(status=st, response=resp):
                                if call_started_at is not None:
                                    llm_wait_s += now - call_started_at
                                    call_started_at = None
                                status = st
                                if st == "error":
                                    err_msg = resp[:500]
            except TimeoutError:
                engine.cancel()
                status = "timeout"
                err_msg = f"task exceeded {task.timeout_s}s wall-clock cap"
            except Exception as exc:
                status = "error"
                err_msg = str(exc)[:500]

            m = session.meta
            turns = m.turn
            model_calls = m.model_calls
            tool_calls = m.tool_calls
            in_tok = m.input_tokens
            cached_tok = m.cached_tokens
            out_tok = m.output_tokens
            think_tok = m.thinking_tokens
            edits = m.transcript_edits
            resolved_model = m.model or resolved_model

        wall = time.monotonic() - t0
        if docker_shell is not None:
            passed, v_rc, v_out = await _run_verifier_docker(task, docker_shell, work_dir)
        else:
            passed, v_rc, v_out = _run_verifier_local(task, work_dir)
    finally:
        if cleanup_sessions:
            await provider.cleanup()
        else:
            await provider.close()
        if docker_shell is not None:
            await docker_shell.stop()

    traj_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in traj_records) + "\n", encoding="utf-8")
    tel = _count_cmd_telemetry(commands_log)
    return TrialRecord(
        run_id=run_id,
        timestamp=utc_now_iso(),
        harness="btr",
        harness_label=harness_label,
        harness_version=__version__,
        shell_backend=shell_backend,
        model=resolved_model,
        task_id=task.task_id,
        category=task.category,
        trial=trial,
        passed=passed,
        status=status,
        verify_exit_code=v_rc,
        verify_output=v_out,
        wall_s=round(wall, 3),
        llm_wait_s=round(llm_wait_s, 3),
        shell_exec_s=round(shell_exec_s, 3),
        turns=turns,
        model_calls=model_calls,
        tool_calls=tool_calls,
        input_tokens=in_tok,
        cached_tokens=cached_tok,
        output_tokens=out_tok,
        thinking_tokens=think_tok,
        cache_hit_rate=round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0,
        transcript_edits=edits,
        transcript_edit_errors=edit_errors,
        transcript_rollbacks=rollbacks,
        mem_invocations=tel["mem_invocations"],
        toolbox_invocations=tel["toolbox_invocations"],
        shell_timeouts=tel["shell_timeouts"],
        shell_nonzero_exits=tel["shell_nonzero_exits"],
        shell_recovered_exits=tel["shell_recovered_exits"],
        trajectory_path=str(traj_path),
        error=err_msg,
    )


def _inspect_memory_db_telemetry(db_path: Path) -> tuple[float, dict[str, int], int, int]:
    """Extract shell exec latency and command telemetry from a `btr` v0.1 or v0.2 `memory.db`."""
    if not db_path.is_file():
        return 0.0, _count_cmd_telemetry([]), 0, 0
    shell_s = 0.0
    commands: list[tuple[str, int, bool]] = []
    edit_errors = 0
    rollbacks = 0
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        rows = conn.execute("SELECT event_type, payload_json FROM events ORDER BY id").fetchall()
        for ev_type, raw_p in rows:
            try:
                payload = json.loads(raw_p or "{}")
            except ValueError:
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            if ev_type == "tool_result":
                dur = float(payload.get("duration_s") or 0.0)
                shell_s += dur
                raw_rc = payload.get("exit_code")
                exit_rc = int(raw_rc) if isinstance(raw_rc, int) and not isinstance(raw_rc, bool) else 0
                commands.append(
                    (
                        str(payload.get("command") or ""),
                        exit_rc,
                        bool(payload.get("killed", False)),
                    )
                )
            elif ev_type == "harness_note":
                if payload.get("edit_error"):
                    edit_errors += 1
                if payload.get("rollback"):
                    rollbacks += 1
    except sqlite3.Error:
        pass
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
    return shell_s, _count_cmd_telemetry(commands), edit_errors, rollbacks


def _run_btr_cli_trial(
    task: BenchmarkTask,
    *,
    run_id: str,
    trial: int,
    sandbox_root: Path,
    btr_cmd: list[str],
    model: str | None,
    harness_label: str,
    harness_version: str,
    traj_dir: Path,
    cleanup_sessions: bool = True,
) -> TrialRecord:
    """Run an external `btr` CLI executable (e.g. `v0.1` checkout or non-editable wheel) headlessly."""
    work_dir, home_dir, _ = _prepare_sandbox(task, sandbox_root)
    cmd = [
        *btr_cmd,
        "--home",
        str(home_dir),
        "--workdir",
        str(work_dir),
        "--max-turns",
        str(task.max_turns),
        "-p",
        task.instruction,
        "--json",
        "--quiet",
    ]
    if model:
        cmd.extend(["--model", model])
    if not cleanup_sessions:
        cmd.append("--no-cleanup")

    t0 = time.monotonic()
    status = "error"
    err_msg = ""
    envelope: dict[str, Any] = {}
    try:
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=task.timeout_s,
        )
        raw_out = proc.stdout.strip()
        if raw_out:
            try:
                parsed = json.loads(raw_out)
                if isinstance(parsed, dict):
                    envelope = parsed
            except ValueError:
                err_msg = f"non-JSON stdout: {raw_out[:300]}"
        status = str(envelope.get("status") or ("done" if proc.returncode == 0 else "error"))
        if status == "error" and not err_msg:
            err_msg = str(envelope.get("response") or proc.stderr).strip()[:500]
    except subprocess.TimeoutExpired:
        status = "timeout"
        err_msg = f"btr-cli timed out after {task.timeout_s}s"
    wall = time.monotonic() - t0

    raw_usage = envelope.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    in_tok = int(usage.get("input_tokens") or 0)
    cached_tok = int(usage.get("cached_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    think_tok = int(usage.get("thinking_tokens") or 0)
    shell_s, tel, edit_errors, rollbacks = _inspect_memory_db_telemetry(home_dir / "memory.db")
    llm_wait_s = max(0.0, wall - shell_s)

    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_path = traj_dir / f"{task.task_id}_t{trial}.json"
    traj_path.write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    passed, v_rc, v_out = _run_verifier_local(task, work_dir)
    return TrialRecord(
        run_id=run_id,
        timestamp=utc_now_iso(),
        harness="btr-cli",
        harness_label=harness_label,
        harness_version=harness_version,
        shell_backend="local",
        model=str(envelope.get("model") or model or ""),
        task_id=task.task_id,
        category=task.category,
        trial=trial,
        passed=passed,
        status=status,
        verify_exit_code=v_rc,
        verify_output=v_out,
        wall_s=round(wall, 3),
        llm_wait_s=round(llm_wait_s, 3),
        shell_exec_s=round(shell_s, 3),
        turns=int(envelope.get("turns") or 0),
        model_calls=int(envelope.get("turns") or 0),
        tool_calls=int(envelope.get("tool_calls") or 0),
        input_tokens=in_tok,
        cached_tokens=cached_tok,
        output_tokens=out_tok,
        thinking_tokens=think_tok,
        cache_hit_rate=round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0,
        transcript_edits=int(envelope.get("transcript_edits") or 0),
        transcript_edit_errors=edit_errors,
        transcript_rollbacks=rollbacks,
        mem_invocations=tel["mem_invocations"],
        toolbox_invocations=tel["toolbox_invocations"],
        shell_timeouts=tel["shell_timeouts"],
        shell_nonzero_exits=tel["shell_nonzero_exits"],
        shell_recovered_exits=tel["shell_recovered_exits"],
        trajectory_path=str(traj_path),
        error=err_msg,
    )


def prepare_isolated_agy_home(
    dest_home: Path,
    *,
    oauth_token_path: Path | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Create a clean isolated `HOME` with only the OAuth token so host `agy` baselines load zero user MCPs/skills."""
    isolated = dest_home.expanduser().resolve()
    cli_dir = isolated / ".gemini" / "antigravity-cli"
    cli_dir.mkdir(parents=True, exist_ok=True)
    src_token = (
        oauth_token_path
        if oauth_token_path is not None
        else Path.home() / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    )
    if src_token.is_file():
        dst_token = cli_dir / "antigravity-oauth-token"
        shutil.copy2(src_token, dst_token)
        with contextlib.suppress(OSError):
            dst_token.chmod(0o600)

    env = {
        k: v
        for k, v in (os.environ if base_env is None else base_env).items()
        if not k.upper().startswith("ANTIGRAVITY_")
    }
    env["HOME"] = str(isolated)
    env["ANTIGRAVITY_CLI_HOME"] = str(cli_dir)
    return env


def _load_agy_conversation_steps(conv_id: str, *, agy_cli_home: Path | None = None) -> list[dict[str, Any]]:
    if not conv_id:
        return []
    cli_home = agy_cli_home if agy_cli_home is not None else (Path.home() / ".gemini" / "antigravity-cli")
    logs = cli_home / "brain" / conv_id / ".system_generated" / "logs"
    for fname in ("transcript_full.jsonl", "transcript.jsonl"):
        p = logs / fname
        if not p.is_file():
            continue
        steps: list[dict[str, Any]] = []
        for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            with contextlib.suppress(ValueError):
                obj = json.loads(line)
                if isinstance(obj, dict):
                    steps.append(obj)
        return steps
    return []


def _run_native_agy_trial(
    task: BenchmarkTask,
    *,
    run_id: str,
    trial: int,
    sandbox_root: Path,
    model: str | None,
    harness_label: str,
    traj_dir: Path,
    cleanup_sessions: bool = True,
) -> TrialRecord:
    """Run native `agy` headlessly in an isolated HOME (--no-server, zero user MCPs/skills)."""
    work_dir, home_dir, extra_bins = _prepare_sandbox(task, sandbox_root)
    isolated_home = sandbox_root / "agy_isolated_home"
    env = prepare_isolated_agy_home(isolated_home)
    env["BTR_HOME"] = str(home_dir)
    env["BTR_PYTHON"] = sys.executable
    path_parts = [str(p) for p in extra_bins] + [str(home_dir / "bin"), env.get("PATH", "")]
    env["PATH"] = os.pathsep.join(p for p in path_parts if p)

    agy_bin = shutil.which("agy") or "agy"
    cmd = [
        agy_bin,
        "-p",
        task.instruction,
        "--no-server",
        "--output-format",
        "json",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--print-timeout",
        f"{task.timeout_s}s",
    ]
    if model:
        cmd.extend(["--model", model])

    t0 = time.monotonic()
    status = "error"
    err_msg = ""
    raw_json: dict[str, Any] = {}
    conv_id = ""
    try:
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=task.timeout_s + 15,
        )
        raw_out = proc.stdout.strip()
        if raw_out:
            try:
                parsed = json.loads(raw_out)
                if isinstance(parsed, dict):
                    raw_json = parsed
            except ValueError:
                # Some versions emit log lines before final JSON object.
                for ln in reversed(raw_out.splitlines()):
                    with contextlib.suppress(ValueError):
                        parsed = json.loads(ln)
                        if isinstance(parsed, dict):
                            raw_json = parsed
                            break
        conv_id = str(raw_json.get("conversation_id") or "")
        status = "done" if proc.returncode == 0 else "error"
        if proc.returncode != 0:
            err_msg = (proc.stderr or raw_out).strip()[:500]
    except subprocess.TimeoutExpired:
        status = "timeout"
        err_msg = f"native agy timed out after {task.timeout_s}s"
    wall = time.monotonic() - t0

    steps = _load_agy_conversation_steps(conv_id, agy_cli_home=Path(env["ANTIGRAVITY_CLI_HOME"]))
    usage, _, resolved_model = extract_usage_from_steps(steps)
    # Fallback to agy JSON top-level usage stats if transcript steps weren't flushed yet.
    if usage.input_tokens == 0 and isinstance(raw_json.get("usage"), dict):
        u_obj = raw_json["usage"]
        unc = int(u_obj.get("input_tokens") or 0)
        cac = int(u_obj.get("cache_read_tokens") or u_obj.get("cache_read_input_tokens") or 0)
        in_tok = unc + cac
        cached_tok = cac
        out_tok = int(u_obj.get("output_tokens") or 0)
        think_tok = int(u_obj.get("thinking_tokens") or 0)
    else:
        in_tok = usage.input_tokens
        cached_tok = usage.cached_tokens
        out_tok = usage.output_tokens
        think_tok = usage.thinking_tokens

    planner_turns = sum(1 for s in steps if s.get("type") == "PLANNER_RESPONSE")
    tool_calls_count = 0
    cmds: list[tuple[str, int, bool]] = []
    for s in steps:
        if s.get("type") == "PLANNER_RESPONSE" and isinstance(s.get("tool_calls"), list):
            for tc in s["tool_calls"]:
                tool_calls_count += 1
                if isinstance(tc, dict):
                    args_obj = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    c_str = str(args_obj.get("CommandLine") or args_obj.get("command") or "")
                    if c_str:
                        cmds.append((c_str, 0, False))

    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_path = traj_dir / f"{task.task_id}_t{trial}.json"
    traj_path.write_text(
        json.dumps({"conversation_id": conv_id, "result": raw_json, "steps_count": len(steps)}, indent=2) + "\n",
        encoding="utf-8",
    )

    if cleanup_sessions and conv_id:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                [agy_bin, "conversations", "delete", conv_id],
                env=env,
                capture_output=True,
                timeout=15,
            )

    tel = _count_cmd_telemetry(cmds)
    passed, v_rc, v_out = _run_verifier_local(task, work_dir)
    return TrialRecord(
        run_id=run_id,
        timestamp=utc_now_iso(),
        harness="agy",
        harness_label=harness_label,
        harness_version="native",
        shell_backend="native-agy",
        model=resolved_model or (model or ""),
        task_id=task.task_id,
        category=task.category,
        trial=trial,
        passed=passed,
        status=status,
        verify_exit_code=v_rc,
        verify_output=v_out,
        wall_s=round(wall, 3),
        llm_wait_s=round(wall, 3),
        shell_exec_s=0.0,
        turns=planner_turns or 1,
        model_calls=planner_turns or 1,
        tool_calls=tool_calls_count,
        input_tokens=in_tok,
        cached_tokens=cached_tok,
        output_tokens=out_tok,
        thinking_tokens=think_tok,
        cache_hit_rate=round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0,
        transcript_edits=0,
        transcript_edit_errors=0,
        transcript_rollbacks=0,
        mem_invocations=tel["mem_invocations"],
        toolbox_invocations=tel["toolbox_invocations"],
        shell_timeouts=0,
        shell_nonzero_exits=0,
        shell_recovered_exits=0,
        trajectory_path=str(traj_path),
        error=err_msg,
    )


def run_benchmark(
    *,
    harness: str = "oracle",
    tasks: list[BenchmarkTask],
    trials: int = 1,
    model: str | None = "gemini-4-hydrogen-low",
    provider_name: str = "agy",
    shell_backend: str = "local",
    docker_image: str = "python:3.13-slim",
    btr_cmd: list[str] | None = None,
    harness_label: str = "",
    harness_version: str = "",
    output_jsonl: Path | None = None,
    sandbox_base: Path = DEFAULT_SANDBOX_DIR,
    cleanup_sessions: bool = True,
    keep_sandboxes: bool = False,
    quiet: bool = False,
) -> tuple[list[TrialRecord], Path]:
    """Execute *tasks* across *trials*, appending full JSONL telemetry after each trial."""
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{harness}-{shell_backend}"
    label = harness_label or f"{harness}"
    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = output_jsonl if output_jsonl is not None else DEFAULT_RESULTS_DIR / f"{run_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traj_dir = out_path.parent / "trajectories" / out_path.stem

    records: list[TrialRecord] = []
    for task in tasks:
        for t_idx in range(1, trials + 1):
            sb_dir = sandbox_base / run_id / f"{task.task_id}_t{t_idx}"
            if not quiet:
                print(f"[bench] {label} | {task.task_id} (trial {t_idx}/{trials})...", file=sys.stderr, flush=True)
            try:
                match harness:
                    case "oracle":
                        rec = _run_oracle_trial(task, run_id=run_id, trial=t_idx, sandbox_root=sb_dir)
                    case "btr":
                        rec = asyncio.run(
                            _run_btr_v02_trial(
                                task,
                                run_id=run_id,
                                trial=t_idx,
                                sandbox_root=sb_dir,
                                model=model,
                                provider_name=provider_name,
                                shell_backend=shell_backend,
                                docker_image=docker_image,
                                traj_dir=traj_dir,
                                harness_label=label,
                                cleanup_sessions=cleanup_sessions,
                            )
                        )
                    case "btr-cli":
                        rec = _run_btr_cli_trial(
                            task,
                            run_id=run_id,
                            trial=t_idx,
                            sandbox_root=sb_dir,
                            btr_cmd=btr_cmd or ["btr"],
                            model=model,
                            harness_label=label,
                            harness_version=harness_version or "cli",
                            traj_dir=traj_dir,
                            cleanup_sessions=cleanup_sessions,
                        )
                    case "agy":
                        rec = _run_native_agy_trial(
                            task,
                            run_id=run_id,
                            trial=t_idx,
                            sandbox_root=sb_dir,
                            model=model,
                            harness_label=label,
                            traj_dir=traj_dir,
                            cleanup_sessions=cleanup_sessions,
                        )
                    case _:
                        raise ValueError(f"Unknown harness {harness!r} (expected: oracle, btr, btr-cli, agy)")
            finally:
                if not keep_sandboxes:
                    shutil.rmtree(sb_dir, ignore_errors=True)

            records.append(rec)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            if not quiet:
                mark = "PASS" if rec.passed else "FAIL"
                print(
                    f"  -> {mark} ({rec.wall_s:.2f}s, turns={rec.turns}, tools={rec.tool_calls}, "
                    f"in={rec.input_tokens:,}, cache={rec.cache_hit_rate * 100:.0f}%)",
                    file=sys.stderr,
                    flush=True,
                )
    return records, out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.runner", description="Run Tier 2 Harbor-shaped btr benchmarks.")
    p.add_argument("--harness", choices=("oracle", "btr", "btr-cli", "agy"), default="oracle")
    p.add_argument("--tasks-dir", default=str(DEFAULT_TASKS_DIR))
    p.add_argument("--task", dest="tasks", action="append", default=None, help="Run specific task ID (repeatable)")
    p.add_argument("--category", dest="categories", action="append", default=None, help="Filter by category")
    p.add_argument("--trials", type=int, default=1, help="Number of trials k per task (for pass^k)")
    p.add_argument("--model", default="gemini-4-hydrogen-low", help="Model slug (default: gemini-4-hydrogen-low)")
    p.add_argument("--provider", default="agy", help="Provider name for --harness btr (default: agy)")
    p.add_argument("--shell", choices=("local", "docker"), default="local", help="Shell backend for --harness btr")
    p.add_argument("--docker-image", default="python:3.13-slim", help="Container image for --shell docker")
    p.add_argument("--btr-cmd", default="btr", help="Command string for --harness btr-cli (e.g. '/path/to/v01/btr')")
    p.add_argument("--label", default="", help="Custom label written to JSONL records")
    p.add_argument("--version-tag", default="", help="Version label for --harness btr-cli")
    p.add_argument("--out", default=None, help="Output JSONL path")
    p.add_argument("--no-cleanup", action="store_true", help="Keep ephemeral provider sessions")
    p.add_argument("--keep-sandboxes", action="store_true", help="Retain trial sandboxes for inspection")
    p.add_argument("--quiet", action="store_true", help="Suppress per-trial stderr progress")
    args = p.parse_args(argv)

    tasks = discover_tasks(
        Path(args.tasks_dir),
        only=set(args.tasks) if args.tasks else None,
        categories=set(args.categories) if args.categories else None,
    )
    if not tasks:
        print("benchmarks.runner: no matching tasks found.", file=sys.stderr)
        return 1

    records, out_path = run_benchmark(
        harness=args.harness,
        tasks=tasks,
        trials=max(1, args.trials),
        model=args.model or None,
        provider_name=args.provider,
        shell_backend=args.shell,
        docker_image=args.docker_image,
        btr_cmd=shlex.split(args.btr_cmd),
        harness_label=args.label,
        harness_version=args.version_tag,
        output_jsonl=Path(args.out) if args.out else None,
        cleanup_sessions=not args.no_cleanup,
        keep_sandboxes=args.keep_sandboxes,
        quiet=args.quiet,
    )
    summary = summarize_results([asdict(r) for r in records], label=args.label or args.harness)
    print(format_summary_markdown(summary))
    print(f"\nSaved JSONL results to: {out_path}")
    return 0 if all(r.passed for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
