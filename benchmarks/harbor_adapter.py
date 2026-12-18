"""Thin Harbor / Terminal-Bench agent adapter for `btr`.

Supports two execution modes without requiring `harbor` to be installed at import time:
  1. Host-provider mode (macOS + Colima): `btr` + native `agy` run on the host while
     `DockerShellExecutor.attach()` executes every shell command inside Harbor's Linux container.
  2. In-container CLI mode (Linux / HTTP API providers): executes `btr -p ... --json` directly inside
     the Harbor container environment via `environment.exec(...)`.
"""
from __future__ import annotations

import json
import shlex
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from btr import __version__
from btr.config import Config, ensure_home
from btr.docker_shell import DockerShellExecutor
from btr.engine import TurnEngine
from btr.events import RunFinishedEvent, ToolEndEvent
from btr.protocols import Provider
from btr.registry import create_provider
from btr.session import SessionStore

__all__ = ["BtrHarborAgent", "HarborAgentContext", "HarborEnvironment"]


@runtime_checkable
class HarborEnvironment(Protocol):
    """Minimal structural subset of Harbor's `BaseEnvironment` contract."""

    async def exec(self, command: str, cwd: str | None = None, timeout_sec: int | None = None) -> Any: ...


@dataclass(slots=True)
class HarborAgentContext:
    """Minimal Harbor `AgentContext` carrier for metrics & metadata."""

    n_input_tokens: int = 0
    n_cache_tokens: int = 0
    n_output_tokens: int = 0
    cost_usd: float | None = None
    metadata: dict[str, Any] | None = None


class BtrHarborAgent:
    """Harbor / Terminal-Bench compatible agent adapter wrapping `btr`'s 3-ring runtime."""

    def __init__(
        self,
        *,
        logs_dir: Path | str,
        model_name: str | None = "gemini-4-hydrogen-low",
        provider_name: str = "agy",
        max_turns: int = 30,
        timeout_s: int = 600,
        cleanup_sessions: bool = True,
        provider_override: Provider | None = None,
    ) -> None:
        self.logs_dir = Path(logs_dir)
        self.model_name = model_name
        self.provider_name = provider_name
        self.max_turns = max_turns
        self.timeout_s = timeout_s
        self.cleanup_sessions = cleanup_sessions
        self._provider_override = provider_override

    @staticmethod
    def name() -> str:
        return "btr"

    def version(self) -> str:
        return __version__

    async def setup(self, environment: HarborEnvironment) -> None:
        """Prepare container environment (no-op for host-attached DockerShellExecutor mode)."""
        _ = environment

    async def run_attached_container(
        self,
        instruction: str,
        *,
        container_id: str,
        host_workdir: Path,
        host_home: Path,
        guest_workdir: str = "/workspace",
        guest_home: str = "/btr_home",
        context: HarborAgentContext | None = None,
    ) -> HarborAgentContext:
        """Run `btr` on the host against an existing Harbor Linux container via `DockerShellExecutor.attach()`."""
        ctx = context if context is not None else HarborAgentContext()
        ensure_home(host_home)
        shell = DockerShellExecutor.attach(
            container_id,
            host_workdir=host_workdir,
            host_home=host_home,
            guest_workdir=guest_workdir,
            guest_home=guest_home,
        )
        cfg = Config(
            workdir=str(host_workdir),
            model=self.model_name,
            max_turns=self.max_turns,
            provider_timeout_s=self.timeout_s,
            cleanup_sessions=self.cleanup_sessions,
        )
        provider = (
            self._provider_override
            if self._provider_override is not None
            else create_provider(self.provider_name, home=host_home, config=cfg, shell_name=shell.shell_name)
        )
        store = SessionStore(host_home)
        t0 = time.monotonic()
        tool_durations_s = 0.0
        finished: RunFinishedEvent | None = None

        try:
            with store.create(cfg, provider=provider.name, shell=shell.shell_name) as session:
                engine = TurnEngine(session=session, provider=provider, shell=shell)
                async for ev in engine.run_turn(instruction):
                    if isinstance(ev, ToolEndEvent):
                        tool_durations_s += ev.duration_s
                    elif isinstance(ev, RunFinishedEvent):
                        finished = ev

                m = session.meta
                ctx.n_input_tokens = m.input_tokens
                ctx.n_cache_tokens = m.cached_tokens
                ctx.n_output_tokens = m.output_tokens
                ctx.metadata = {
                    "session_id": session.session_id,
                    "status": finished.status if finished else "error",
                    "turns": m.turn,
                    "tool_calls": m.tool_calls,
                    "transcript_edits": m.transcript_edits,
                    "thinking_tokens": m.thinking_tokens,
                    "model": m.model,
                    "wall_s": round(time.monotonic() - t0, 3),
                    "shell_exec_s": round(tool_durations_s, 3),
                }
        finally:
            if self.cleanup_sessions:
                await provider.cleanup()
            else:
                await provider.close()

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "btr_harbor_result.json").write_text(
            json.dumps(asdict(ctx), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return ctx

    async def run(
        self,
        instruction: str,
        environment: HarborEnvironment,
        context: HarborAgentContext | None = None,
    ) -> HarborAgentContext:
        """Harbor `BaseAgent.run()` entry point executing `btr -p ... --json` inside *environment*."""
        ctx = context if context is not None else HarborAgentContext()
        parts = [
            "btr",
            "--provider",
            self.provider_name,
            "--max-turns",
            str(self.max_turns),
            "--json",
            "--quiet",
            "-p",
            instruction,
        ]
        if self.model_name:
            parts.extend(["--model", self.model_name])
        if not self.cleanup_sessions:
            parts.append("--no-cleanup")
        cmd = " ".join(shlex.quote(p) for p in parts)
        res = await environment.exec(cmd, timeout_sec=self.timeout_s)
        stdout = str(getattr(res, "stdout", "") or "").strip()
        if stdout:
            try:
                env_json = json.loads(stdout)
            except ValueError:
                env_json = {}
            if isinstance(env_json, dict):
                raw_usage = env_json.get("usage")
                usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
                ctx.n_input_tokens = int(usage.get("input_tokens") or 0)
                ctx.n_cache_tokens = int(usage.get("cached_tokens") or 0)
                ctx.n_output_tokens = int(usage.get("output_tokens") or 0)
                ctx.metadata = env_json

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "btr_harbor_result.json").write_text(
            json.dumps(asdict(ctx), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return ctx
