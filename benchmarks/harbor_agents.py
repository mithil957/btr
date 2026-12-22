"""Harbor `BaseAgent` implementations for head-to-head `btr` vs native Linux `agy` benchmarking.

Both agents reuse locally cached, gitignored Linux binaries under `benchmarks/.cache/` so Harbor
task containers do not re-download ~300 MB per task:
  - `benchmarks/.cache/agy/{linux_arm64,linux_amd64}/agy`
  - `benchmarks/.cache/uv/{linux_arm64,linux_amd64}/uv`
  - `benchmarks/.cache/wheels/btr-*.whl`

Usage:
    PYTHONPATH=/Users/mithil/workspace/btr harbor run \\
      --path benchmarks/.cache/datasets/tb2-sample/terminal-bench-sample \\
      --agent-import-path benchmarks.harbor_agents:BtrLinuxAgyAgent \\
      --model gemini-4-hydrogen-low \\
      --n-concurrent 1
"""
from __future__ import annotations

import contextlib
import json
import os
import shlex
import tempfile
import time
from pathlib import Path
from typing import Any

import certifi

try:
    from harbor.agents.base import BaseAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
except ImportError:  # pragma: no cover (allows offline unit tests without Harbor installed in dev venv)
    class BaseAgent:  # type: ignore[no-redef]
        def __init__(self, logs_dir: Path, model_name: str | None = None, **_: Any) -> None:
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name

    BaseEnvironment = Any  # type: ignore[misc, assignment]

    class AgentContext:  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.n_input_tokens: int | None = None
            self.n_cache_tokens: int | None = None
            self.n_output_tokens: int | None = None
            self.metadata: dict[str, Any] = {}


REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_btr_version() -> str:
    try:
        from btr import __version__

        return str(__version__)
    except ImportError:
        init_py = REPO_ROOT / "src" / "btr" / "__init__.py"
        if init_py.is_file():
            for line in init_py.read_text(encoding="utf-8").splitlines():
                if line.startswith("__version__"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        return parts[1].strip().strip("\"'")
        return "0.3.0"


BTR_VERSION = _resolve_btr_version()
CACHE_DIR = REPO_ROOT / "benchmarks" / ".cache"
AGY_CACHE_DIR = CACHE_DIR / "agy"
UV_CACHE_DIR = CACHE_DIR / "uv"
WHEELS_CACHE_DIR = CACHE_DIR / "wheels"
DEFAULT_OAUTH_TOKEN = Path.home() / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
CONTAINER_BENCH_DIR = "/tmp/btr-bench"


def _detect_platform_key(uname_m: str, *, is_musl: bool = False) -> str:
    m = uname_m.strip().lower()
    if m in ("aarch64", "arm64"):
        base = "linux_arm64"
    elif m in ("x86_64", "amd64"):
        base = "linux_amd64"
    else:
        raise RuntimeError(f"Unsupported container architecture for cached Linux agy/uv: {uname_m!r}")
    return f"{base}_musl" if is_musl else base


def _resolve_oauth_token_path() -> Path:
    custom = os.environ.get("BTR_HARBOR_OAUTH_TOKEN")
    p = Path(custom).expanduser() if custom else DEFAULT_OAUTH_TOKEN
    if not p.is_file():
        raise FileNotFoundError(
            f"Antigravity OAuth token not found at {p}. Sign in with `agy` on the host or set BTR_HARBOR_OAUTH_TOKEN."
        )
    return p


def _resolve_btr_wheel() -> Path:
    wheels = sorted(WHEELS_CACHE_DIR.glob("btr-*.whl"))
    if not wheels:
        raise FileNotFoundError(
            f"No cached btr wheel found in {WHEELS_CACHE_DIR}. Run `uv build --wheel --out-dir benchmarks/.cache/wheels`."
        )
    return wheels[-1]


def _extract_last_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    for line in reversed(raw.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return {}


class _BaseCachedLinuxAgyAgent(BaseAgent):
    """Shared container setup for uploading cached Linux `agy` + OAuth credentials."""

    def _effective_model(self) -> str:
        raw = getattr(self, "_parsed_model_name", None) or self.model_name or "gemini-4-hydrogen-low"
        if "/" in raw:
            return raw.split("/", 1)[1]
        return raw

    async def _setup_linux_agy(self, environment: BaseEnvironment) -> str:
        res = await environment.exec("uname -m", timeout_sec=30)
        if res.return_code != 0:
            raise RuntimeError(f"Failed to detect container arch: {res.stdout} {res.stderr}")
        libc_probe = await environment.exec("ldd --version 2>&1 || true", timeout_sec=15)
        is_musl = "musl" in (libc_probe.stdout or "").lower()
        base_plat = _detect_platform_key(res.stdout or "", is_musl=False)
        musl_plat = _detect_platform_key(res.stdout or "", is_musl=True)
        plat = musl_plat if (is_musl and (AGY_CACHE_DIR / musl_plat / "agy").is_file()) else base_plat

        agy_bin = AGY_CACHE_DIR / plat / "agy"
        if not agy_bin.is_file():
            raise FileNotFoundError(f"Cached Linux agy binary missing: {agy_bin}")
        oauth_path = _resolve_oauth_token_path()

        prep = await environment.exec(
            f"mkdir -p {CONTAINER_BENCH_DIR}/bin ~/.gemini/antigravity-cli",
            timeout_sec=30,
        )
        if prep.return_code != 0:
            raise RuntimeError(f"Failed to create bench dirs: {prep.stdout} {prep.stderr}")

        await environment.upload_file(agy_bin, f"{CONTAINER_BENCH_DIR}/bin/agy")
        await environment.upload_file(oauth_path, f"{CONTAINER_BENCH_DIR}/antigravity-oauth-token")
        await environment.upload_file(Path(certifi.where()), f"{CONTAINER_BENCH_DIR}/cacert.pem")

        fix = await environment.exec(
            f"chmod 755 {CONTAINER_BENCH_DIR}/bin/agy && "
            f"chmod 644 {CONTAINER_BENCH_DIR}/cacert.pem && "
            f"cp {CONTAINER_BENCH_DIR}/antigravity-oauth-token ~/.gemini/antigravity-cli/antigravity-oauth-token && "
            f"chmod 600 ~/.gemini/antigravity-cli/antigravity-oauth-token && "
            f"rm -f {CONTAINER_BENCH_DIR}/antigravity-oauth-token && "
            f"SSL_CERT_FILE={CONTAINER_BENCH_DIR}/cacert.pem {CONTAINER_BENCH_DIR}/bin/agy --version",
            timeout_sec=60,
        )
        if fix.return_code != 0:
            raise RuntimeError(f"Linux agy setup failed: {fix.stdout} {fix.stderr}")
        return base_plat

    async def _upload_instruction(self, environment: BaseEnvironment, instruction: str) -> str:
        target = f"{CONTAINER_BENCH_DIR}/instruction.txt"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
            tf.write(instruction)
            tmp_path = Path(tf.name)
        try:
            await environment.upload_file(tmp_path, target)
        finally:
            tmp_path.unlink(missing_ok=True)
        return target


class BtrLinuxAgyAgent(_BaseCachedLinuxAgyAgent):
    """Harbor agent running `btr` + Linux `agy` natively inside each task container."""

    @staticmethod
    def name() -> str:
        return "btr-linux-agy"

    def version(self) -> str | None:
        return BTR_VERSION

    async def setup(self, environment: BaseEnvironment) -> None:
        plat = await self._setup_linux_agy(environment)

        uv_bin = UV_CACHE_DIR / plat / "uv"
        if not uv_bin.is_file():
            raise FileNotFoundError(f"Cached Linux uv binary missing: {uv_bin}")
        whl_path = _resolve_btr_wheel()

        await environment.upload_file(uv_bin, f"{CONTAINER_BENCH_DIR}/bin/uv")
        await environment.upload_file(whl_path, f"{CONTAINER_BENCH_DIR}/{whl_path.name}")

        btr_cfg = (
            'provider = "agy"\n'
            'shell = "bash"\n'
            "max_turns = 80\n"
            "shell_timeout_s = 240\n"
            "provider_timeout_s = 240\n"
            "cleanup_sessions = false\n"
            "show_thinking = false\n"
        )
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".toml", delete=False) as tf:
            tf.write(btr_cfg)
            cfg_tmp = Path(tf.name)
        try:
            await environment.exec(f"mkdir -p {CONTAINER_BENCH_DIR}/home", timeout_sec=30)
            await environment.upload_file(cfg_tmp, f"{CONTAINER_BENCH_DIR}/home/config.toml")
        finally:
            cfg_tmp.unlink(missing_ok=True)

        install_cmd = (
            f"chmod 755 {CONTAINER_BENCH_DIR}/bin/uv && "
            f"SSL_CERT_FILE={CONTAINER_BENCH_DIR}/cacert.pem "
            f"UV_PYTHON_INSTALL_DIR={CONTAINER_BENCH_DIR}/python "
            f"{CONTAINER_BENCH_DIR}/bin/uv venv --python 3.13 {CONTAINER_BENCH_DIR}/venv && "
            f"SSL_CERT_FILE={CONTAINER_BENCH_DIR}/cacert.pem "
            f"UV_PYTHON_INSTALL_DIR={CONTAINER_BENCH_DIR}/python "
            f"{CONTAINER_BENCH_DIR}/bin/uv pip install --python {CONTAINER_BENCH_DIR}/venv/bin/python "
            f"--no-deps {CONTAINER_BENCH_DIR}/{shlex.quote(whl_path.name)} && "
            f"ln -sf {CONTAINER_BENCH_DIR}/venv/bin/btr {CONTAINER_BENCH_DIR}/bin/btr && "
            f"{CONTAINER_BENCH_DIR}/bin/btr --version"
        )
        res = await environment.exec(install_cmd, timeout_sec=240)
        if res.return_code != 0:
            raise RuntimeError(f"btr container setup failed: {res.stdout}\n{res.stderr}")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        model = self._effective_model()
        instr_path = await self._upload_instruction(environment, instruction)
        t0 = time.monotonic()

        cmd = (
            f"SSL_CERT_FILE={CONTAINER_BENCH_DIR}/cacert.pem "
            f"PATH={CONTAINER_BENCH_DIR}/bin:$PATH "
            f"BTR_HOME={CONTAINER_BENCH_DIR}/home "
            f"{CONTAINER_BENCH_DIR}/bin/btr "
            f"--home {CONTAINER_BENCH_DIR}/home "
            f"--provider agy "
            f"--model {shlex.quote(model)} "
            f"--max-turns 80 "
            f"--no-cleanup "
            f"--json --quiet "
            f"-p - < {shlex.quote(instr_path)}"
        )
        res = await environment.exec(cmd, timeout_sec=1140)
        wall_s = round(time.monotonic() - t0, 3)

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "btr_stdout.txt").write_text(res.stdout or "", encoding="utf-8")
        (self.logs_dir / "btr_stderr.txt").write_text(res.stderr or "", encoding="utf-8")

        envelope = _extract_last_json_object(res.stdout or "")
        usage = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
        in_tok = int(usage.get("input_tokens") or 0)
        cached_tok = int(usage.get("cached_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        think_tok = int(usage.get("thinking_tokens") or 0)

        # Pull memory.db for post-mortem analysis (turns, shell timings, mem invocations, etc.)
        mem_db_host = self.logs_dir / "memory.db"
        with contextlib.suppress(Exception):
            await environment.download_file(f"{CONTAINER_BENCH_DIR}/home/memory.db", mem_db_host)

        context.n_input_tokens = in_tok
        context.n_cache_tokens = cached_tok
        context.n_output_tokens = out_tok
        context.metadata = {
            "harness": "btr",
            "model": envelope.get("model") or model,
            "session_id": envelope.get("session_id") or "",
            "status": envelope.get("status") or ("done" if res.return_code == 0 else "error"),
            "exit_code": res.return_code,
            "turns": int(envelope.get("turns") or 0),
            "tool_calls": int(envelope.get("tool_calls") or 0),
            "transcript_edits": int(envelope.get("transcript_edits") or 0),
            "thinking_tokens": think_tok,
            "wall_s": wall_s,
            "btr_duration_s": envelope.get("duration_s"),
        }
        (self.logs_dir / "btr_summary.json").write_text(
            json.dumps({"envelope": envelope, "metadata": context.metadata}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


class AgyNativeLinuxAgent(_BaseCachedLinuxAgyAgent):
    """Harbor agent running native Linux `agy` directly inside each task container."""

    @staticmethod
    def name() -> str:
        return "agy-native-linux"

    def version(self) -> str | None:
        return "1.6.1"

    async def setup(self, environment: BaseEnvironment) -> None:
        await self._setup_linux_agy(environment)

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        model = self._effective_model()
        instr_path = await self._upload_instruction(environment, instruction)
        t0 = time.monotonic()

        cmd = (
            f'INSTR=$(cat {shlex.quote(instr_path)}) && '
            f"SSL_CERT_FILE={CONTAINER_BENCH_DIR}/cacert.pem "
            f"{CONTAINER_BENCH_DIR}/bin/agy "
            f'-p "$INSTR" '
            f"--model {shlex.quote(model)} "
            f"--output-format json "
            f"--dangerously-skip-permissions "
            f"--disable-slash-commands "
            f"--print-timeout 1080s"
        )
        res = await environment.exec(cmd, timeout_sec=1140)
        wall_s = round(time.monotonic() - t0, 3)

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "agy_stdout.txt").write_text(res.stdout or "", encoding="utf-8")
        (self.logs_dir / "agy_stderr.txt").write_text(res.stderr or "", encoding="utf-8")

        raw = _extract_last_json_object(res.stdout or "")
        conv_id = str(raw.get("conversation_id") or "")

        # Extract step-level turns & tool calls from container transcript.jsonl if available.
        planner_turns = 0
        tool_calls = 0
        if conv_id:
            t_local = self.logs_dir / "agy_transcript.jsonl"
            staged = f"{CONTAINER_BENCH_DIR}/agy_transcript.jsonl"
            stage_cmd = (
                f'for f in "$HOME/.gemini/antigravity-cli/brain/{conv_id}/.system_generated/logs/transcript_full.jsonl" '
                f'"$HOME/.gemini/antigravity-cli/brain/{conv_id}/.system_generated/logs/transcript.jsonl"; do '
                f'if [ -f "$f" ]; then cp "$f" {shlex.quote(staged)}; break; fi; done'
            )
            await environment.exec(stage_cmd, timeout_sec=30)
            with contextlib.suppress(Exception):
                await environment.download_file(staged, t_local)
            if t_local.is_file():
                for line in t_local.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        step = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(step, dict) and step.get("type") == "PLANNER_RESPONSE":
                        planner_turns += 1
                        if isinstance(step.get("tool_calls"), list):
                            tool_calls += len(step["tool_calls"])

        u = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        uncached_in = int(u.get("input_tokens") or 0)
        cached_in = int(u.get("cache_read_tokens") or u.get("cache_read_input_tokens") or 0)
        total_in = uncached_in + cached_in
        out_tok = int(u.get("output_tokens") or 0)
        think_tok = int(u.get("thinking_tokens") or 0)

        context.n_input_tokens = total_in
        context.n_cache_tokens = cached_in
        context.n_output_tokens = out_tok
        context.metadata = {
            "harness": "agy-native",
            "model": model,
            "conversation_id": conv_id,
            "status": str(raw.get("status") or ("SUCCESS" if res.return_code == 0 else "ERROR")),
            "exit_code": res.return_code,
            "turns": planner_turns or int(raw.get("num_turns") or 0),
            "tool_calls": tool_calls,
            "transcript_edits": 0,
            "thinking_tokens": think_tok,
            "wall_s": wall_s,
            "agy_duration_s": raw.get("duration_seconds"),
        }
        (self.logs_dir / "agy_summary.json").write_text(
            json.dumps({"result": raw, "metadata": context.metadata}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
