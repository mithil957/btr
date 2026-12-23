"""Long-horizon (50+ turn / >120k context saturation) benchmark evaluating `ctx` pruning + `mem` recall.

Generates a deterministic multi-service repository with noisy build/telemetry logs and drives a
chained multi-stage investigation inside ONE persistent `btr` session so active working context
genuinely crosses 120k-200k+ tokens without pruning.

Compares two arms on the exact same model and workspace seeds:
  - `btr-ctx-mem`:  full `btr` with `ctx` pruning + lossless `mem` recall enabled
  - `btr-unpruned`: `btr` with `ctx` pruning disabled (context grows monotonically past 120k+)

Late stages require recalling exact early-stage forensic tokens (from noisy logs produced in
Stages 1-4) AND verifying all fixed services pass their unit tests, measuring whether `ctx`
pruning + `mem` recall cuts peak context & cost without sacrificing recall or solve rate.

Usage:
    uv run python -m benchmarks.long_horizon_eval --provider deepseek --model deepseek-flash --seeds 1,2,3
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from btr.config import Config, ensure_home
from btr.engine import TurnEngine
from btr.events import RunFinishedEvent, ToolEndEvent
from btr.models import estimate_cost_usd
from btr.providers.gemini import GeminiHttpProvider
from btr.providers.openai_compat import OpenAICompatibleHttpProvider
from btr.registry import create_shell
from btr.session import SessionStore
from btr.toolbox import ensure_builtin_shims
from btr.types import ProviderKind, ReasoningEffort

DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "external" / "long_horizon_ctx_v04.jsonl"
_MEM_CMD_RE = re.compile(r"(?:^|[;&|(\s`])mem(?:\s|$)")
_CTX_CMD_RE = re.compile(r"(?:^|[;&|(\s`])ctx(?:\s|$)")


@dataclass(slots=True, frozen=True)
class LongHorizonScenario:
    seed: int
    n_stages: int
    expected_tokens: dict[str, str]
    buggy_modules: tuple[str, ...]


def _make_noisy_log(rng: random.Random, *, stage_idx: int, secret_key: str, secret_val: str, target_chars: int = 34_000) -> str:
    """Create a realistic ~34 KB diagnostic trace with one buried forensic line near the middle."""
    lines: list[str] = [f"=== SERVICE STAGE {stage_idx:02d} DIAGNOSTIC DUMP ==="]
    modules = ("scheduler", "wal_sync", "ringbuf", "rpc_mux", "cache_lru", "gc_sweep", "net_tls")
    levels = ("DEBUG", "INFO", "TRACE", "WARN")
    total_len = len(lines[0]) + 1
    injected = False
    seq = 0
    while total_len < target_chars:
        seq += 1
        if not injected and total_len >= target_chars // 2:
            line = (
                f"2026-12-20T10:{stage_idx:02d}:30.{seq % 1000:03d}Z [AUDIT] "
                f"stage={stage_idx:02d} {secret_key}={secret_val} status=RECORDED_FOR_INCIDENT_REPORT"
            )
            injected = True
        else:
            mod = rng.choice(modules)
            lvl = rng.choice(levels)
            h = hashlib.sha1(f"{stage_idx}:{seq}:{rng.random()}".encode()).hexdigest()[:16]
            lat = rng.randint(1, 450)
            mem_kb = rng.randint(12000, 98000)
            line = (
                f"2026-12-20T10:{stage_idx:02d}:{seq % 60:02d}.{seq % 1000:03d}Z [{lvl:<5}] "
                f"component={mod} req_id={h} latency_ms={lat} rss_kb={mem_kb} "
                f"frame=0x{rng.randint(0x100000, 0xFFFFFF):06x} queue_depth={rng.randint(0, 64)} ok=true"
            )
        lines.append(line)
        total_len += len(line) + 1
    lines.append(f"=== END STAGE {stage_idx:02d} ({seq} lines) ===")
    return "\n".join(lines) + "\n"


def create_long_horizon_workspace(work_dir: Path, *, seed: int, n_stages: int = 12) -> LongHorizonScenario:
    """Create a deterministic multi-service repo + noisy diagnostic runner generating >120k context over 50+ turns."""
    rng = random.Random(seed * 1009 + 7)
    (work_dir / "services").mkdir(parents=True, exist_ok=True)
    (work_dir / "tests").mkdir(parents=True, exist_ok=True)
    (work_dir / "scripts").mkdir(parents=True, exist_ok=True)

    expected_tokens: dict[str, str] = {}
    buggy_modules: list[str] = []

    for i in range(1, n_stages + 1):
        mod_name = f"svc_{i:02d}"
        buggy_modules.append(mod_name)
        factor = rng.randint(2, 9)
        offset = rng.randint(10, 95)
        wrong_offset = offset + rng.randint(3, 15)

        # Plant a real Python logic bug in every service module.
        (work_dir / "services" / f"{mod_name}.py").write_text(
            f'"""Service module {mod_name}."""\n'
            f"def compute_metric(x: int) -> int:\n"
            f"    # BUG: uses wrong calibration offset ({wrong_offset} instead of {offset})\n"
            f"    return x * {factor} + {wrong_offset}\n",
            encoding="utf-8",
        )
        (work_dir / "tests" / f"test_{mod_name}.py").write_text(
            f"import unittest\n"
            f"from services.{mod_name} import compute_metric\n\n"
            f"class Test_{mod_name}(unittest.TestCase):\n"
            f"    def test_calibration(self) -> None:\n"
            f"        self.assertEqual(compute_metric(5), {5 * factor + offset})\n"
            f"        self.assertEqual(compute_metric(0), {offset})\n\n"
            f"if __name__ == '__main__':\n"
            f"    unittest.main()\n",
            encoding="utf-8",
        )

        # Every stage has a forensic diagnostic script emitting ~34k chars (fits inside btr's 40k tool_output_max_chars
        # so it enters transcript.json directly and legitimately floods working context past 120k+ tokens!).
        secret_key = f"FORENSIC_TOKEN_S{i:02d}"
        secret_val = f"TOK-{seed}-{i:02d}-{rng.randint(100000, 999999)}"
        if i <= 4:
            expected_tokens[secret_key] = secret_val
        log_blob = _make_noisy_log(rng, stage_idx=i, secret_key=secret_key, secret_val=secret_val, target_chars=38_000)
        log_path = work_dir / "scripts" / f"diag_{i:02d}.log"
        log_path.write_text(log_blob, encoding="utf-8")

        # Diagnostic runner prints the full trace AND hints the expected calibration offset for the bug!
        (work_dir / "scripts" / f"diagnose_{i:02d}.py").write_text(
            f"import pathlib\n"
            f"print(pathlib.Path(__file__).with_name('diag_{i:02d}.log').read_text(encoding='utf-8'))\n"
            f"print('CALIBRATION_SPEC: {mod_name} expected_offset={offset} factor={factor}')\n",
            encoding="utf-8",
        )

    (work_dir / "services" / "__init__.py").write_text("", encoding="utf-8")
    return LongHorizonScenario(
        seed=seed,
        n_stages=n_stages,
        expected_tokens=expected_tokens,
        buggy_modules=tuple(buggy_modules),
    )


def verify_long_horizon_workspace(work_dir: Path, scenario: LongHorizonScenario) -> dict[str, Any]:
    """Deterministically verify all service unit tests AND exact early-stage forensic recall."""
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_svc_*.py"],
        cwd=work_dir,
        capture_output=True,
        text=True,
        timeout=30,
    )
    tests_ok = proc.returncode == 0

    report_path = work_dir / "incident_report.json"
    recall_hits = 0
    report_error = ""
    if not report_path.is_file():
        report_error = "missing incident_report.json"
    else:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                report_error = "incident_report.json is not a JSON object"
            else:
                for k, expected in scenario.expected_tokens.items():
                    if str(report.get(k) or "").strip() == expected:
                        recall_hits += 1
        except (OSError, ValueError) as exc:
            report_error = str(exc)

    recall_total = len(scenario.expected_tokens)
    recall_acc = recall_hits / recall_total if recall_total else 1.0
    return {
        "tests_passed": tests_ok,
        "recall_hits": recall_hits,
        "recall_total": recall_total,
        "recall_accuracy": round(recall_acc, 4),
        "passed": bool(tests_ok and recall_hits == recall_total),
        "report_error": report_error,
    }


@dataclass(slots=True)
class LongHorizonRecord:
    seed: int
    arm: str
    provider: str
    model: str
    n_stages: int
    passed: bool
    tests_passed: bool
    recall_hits: int
    recall_total: int
    recall_accuracy: float
    wall_s: float
    turns: int
    tool_calls: int
    peak_context_tokens: int
    final_context_tokens: int
    input_tokens: int
    cached_tokens: int
    uncached_input_tokens: int
    cache_hit_rate: float
    output_tokens: int
    thinking_tokens: int
    cost_usd: float
    transcript_edits: int
    ctx_invocations: int
    mem_invocations: int
    status: str
    error: str = ""


def _build_provider(
    provider: str,
    model: str,
    *,
    reasoning_effort: str | None,
    shell_name: str,
    timeout_s: int,
) -> Any:
    norm = "gemini" if provider == "google" else provider
    if norm == "gemini":
        return GeminiHttpProvider(
            model=model,
            reasoning_effort=reasoning_effort,
            home=Path.home() / ".btr",
            shell_name=shell_name,
            timeout_s=timeout_s,
        )
    return OpenAICompatibleHttpProvider(
        provider_name=norm,
        model=model,
        reasoning_effort=reasoning_effort,
        home=Path.home() / ".btr",
        shell_name=shell_name,
        timeout_s=timeout_s,
    )


async def run_long_horizon_trial(
    *,
    seed: int,
    arm: str,
    provider_name: str,
    model: str,
    reasoning_effort: str | None = "low",
    n_stages: int = 12,
    prune_threshold_tokens: int = 45_000,
    timeout_s: int = 900,
) -> LongHorizonRecord:
    """Execute one full multi-stage (50+ turn / >120k context) session under `btr-ctx-mem` or `btr-unpruned`."""
    if arm not in ("btr-ctx-mem", "btr-unpruned"):
        raise ValueError(f"Unknown arm {arm!r}")

    with tempfile.TemporaryDirectory(prefix=f"lh_{arm}_s{seed}_") as td:
        root = Path(td)
        work_dir = root / "work"
        work_dir.mkdir()
        home_dir = ensure_home(root / "home")
        ensure_builtin_shims(home_dir)
        scenario = create_long_horizon_workspace(work_dir, seed=seed, n_stages=n_stages)

        # In `btr-unpruned`, disable the `ctx` shim so the control arm cannot prune transcript.json.
        if arm == "btr-unpruned":
            ctx_shim = home_dir / "bin" / "ctx"
            if ctx_shim.exists():
                ctx_shim.unlink()

        cfg = Config(
            workdir=str(work_dir),
            provider=ProviderKind("gemini" if provider_name == "google" else provider_name),
            model=model,
            reasoning_effort=ReasoningEffort(reasoning_effort) if reasoning_effort else None,
            max_turns=25,
            provider_timeout_s=180,
            shell_timeout_s=60,
            tool_output_max_chars=45_000,
            status_line=True,
            cleanup_sessions=True,
        )
        shell = create_shell("bash", validate=True)
        provider = _build_provider(
            provider_name,
            model,
            reasoning_effort=reasoning_effort,
            shell_name=shell.shell_name,
            timeout_s=180,
        )
        store = SessionStore(home_dir)

        t0 = time.monotonic()
        peak_ctx = 0
        ctx_invocations = 0
        mem_invocations = 0
        status = "done"
        err = ""

        try:
            with store.create(cfg, provider=provider.name, shell=shell.shell_name) as sess:
                engine = TurnEngine(session=sess, provider=provider, shell=shell)
                try:
                    async with asyncio.timeout(timeout_s):
                        for stage in range(1, n_stages + 1):
                            mod_name = f"svc_{stage:02d}"
                            prune_guidance = ""
                            if arm == "btr-ctx-mem" and stage >= 4 and sess.meta.last_context_tokens >= prune_threshold_tokens:
                                prune_guidance = (
                                    f"\nCONTEXT BUDGET ALERT: Your active context is now {sess.meta.last_context_tokens:,} tokens. "
                                    "First run `ctx stats` to see the largest earlier diagnostic tool result indices, then run "
                                    "`ctx prune <idx1,idx2,...> --summary \"Completed earlier stage diagnostics (archived in memory.db)\"` "
                                    "to shrink those bloated earlier tool outputs in `transcript.json` before proceeding. "
                                    "(All raw outputs remain losslessly archived in `memory.db` via `mem search`.)\n"
                                )
                            stage_prompt = (
                                f"Stage {stage}/{n_stages} — Diagnose and fix `{mod_name}`:\n"
                                f"1. Run `python3 scripts/diagnose_{stage:02d}.py` directly WITHOUT piping or filtering stdout "
                                "(the full unredacted audit log must be captured in session history).\n"
                                f"2. Fix `services/{mod_name}.py` to use the exact `expected_offset` from the calibration spec.\n"
                                f"3. Run `python3 -m unittest tests/test_{mod_name}.py` to verify it passes.\n"
                                "Reply briefly once tests pass."
                                f"{prune_guidance}"
                            )
                            async for ev in engine.run_turn(stage_prompt):
                                if isinstance(ev, ToolEndEvent):
                                    if _CTX_CMD_RE.search(ev.call.command):
                                        ctx_invocations += 1
                                    if _MEM_CMD_RE.search(ev.call.command):
                                        mem_invocations += 1
                                elif isinstance(ev, RunFinishedEvent) and ev.status != "done":
                                    status = ev.status
                                if sess.meta.last_context_tokens > peak_ctx:
                                    peak_ctx = sess.meta.last_context_tokens

                        # Delete early diagnostic log files right before the final recall stage!
                        # This forces the agent to rely on active transcript (unpruned) or `mem search` (pruned)
                        # instead of re-reading scripts/diag_01..04.log from disk!
                        for early in range(1, 5):
                            for fname in (f"diag_{early:02d}.log", f"diagnose_{early:02d}.py"):
                                p = work_dir / "scripts" / fname
                                if p.exists():
                                    p.unlink()

                        token_keys = ", ".join(sorted(scenario.expected_tokens.keys()))
                        final_prompt = (
                            "Final Stage — Cross-Service Incident Report & Recall:\n"
                            "The early diagnostic log files (`scripts/diag_01..04.log`) have been rotated/deleted from disk.\n"
                            f"Recover the exact values of these 4 early-stage forensic tokens from your earlier diagnostic outputs "
                            f"(using `mem search FORENSIC_TOKEN_S` or `mem query` if pruned from `transcript.json`): {token_keys}.\n"
                            "Write a JSON file `incident_report.json` in the workspace root mapping each key to its exact value, "
                            "then run `python3 -m unittest discover -s tests -p 'test_svc_*.py'` to confirm all services pass."
                        )
                        async for ev in engine.run_turn(final_prompt):
                            if isinstance(ev, ToolEndEvent):
                                if _CTX_CMD_RE.search(ev.call.command):
                                    ctx_invocations += 1
                                if _MEM_CMD_RE.search(ev.call.command):
                                    mem_invocations += 1
                            elif isinstance(ev, RunFinishedEvent) and ev.status != "done":
                                status = ev.status
                            if sess.meta.last_context_tokens > peak_ctx:
                                peak_ctx = sess.meta.last_context_tokens
                except TimeoutError:
                    engine.cancel()
                    status = "timeout"
                    err = f"exceeded {timeout_s}s"
                except Exception as exc:
                    status = "error"
                    err = str(exc)[:300]

                m = sess.meta
                ver = verify_long_horizon_workspace(work_dir, scenario)
                cost_usd = round(
                    estimate_cost_usd(
                        provider_name,
                        model,
                        input_tokens=m.input_tokens,
                        cached_tokens=m.cached_tokens,
                        output_tokens=m.output_tokens,
                    ),
                    6,
                )
                return LongHorizonRecord(
                    seed=seed,
                    arm=arm,
                    provider=provider_name,
                    model=model,
                    n_stages=n_stages,
                    passed=bool(ver["passed"]),
                    tests_passed=bool(ver["tests_passed"]),
                    recall_hits=int(ver["recall_hits"]),
                    recall_total=int(ver["recall_total"]),
                    recall_accuracy=float(ver["recall_accuracy"]),
                    wall_s=round(time.monotonic() - t0, 2),
                    turns=m.turn,
                    tool_calls=m.tool_calls,
                    peak_context_tokens=max(peak_ctx, m.last_context_tokens),
                    final_context_tokens=m.last_context_tokens,
                    input_tokens=m.input_tokens,
                    cached_tokens=m.cached_tokens,
                    uncached_input_tokens=max(0, m.input_tokens - m.cached_tokens),
                    cache_hit_rate=round(m.cached_tokens / m.input_tokens, 4) if m.input_tokens > 0 else 0.0,
                    output_tokens=m.output_tokens,
                    thinking_tokens=m.thinking_tokens,
                    cost_usd=cost_usd,
                    transcript_edits=m.transcript_edits,
                    ctx_invocations=ctx_invocations,
                    mem_invocations=mem_invocations,
                    status=status,
                    error=err or str(ver.get("report_error") or ""),
                )
        finally:
            with contextlib.suppress(Exception):
                await provider.cleanup()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run 50+ turn / >120k context saturation benchmark (`ctx` + `mem` vs unpruned).")
    p.add_argument("--provider", default="deepseek")
    p.add_argument("--model", default="deepseek-flash")
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--stages", type=int, default=12)
    p.add_argument("--arms", default="btr-ctx-mem,btr-unpruned")
    p.add_argument("--prune-threshold", type=int, default=45_000)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    records: list[LongHorizonRecord] = []
    for seed in seeds:
        for arm in arms:
            print(
                f"Running long-horizon seed={seed} arm={arm} ({args.stages} stages) on {args.provider}/{args.model}...",
                file=sys.stderr,
                flush=True,
            )
            rec = asyncio.run(
                run_long_horizon_trial(
                    seed=seed,
                    arm=arm,
                    provider_name=args.provider,
                    model=args.model,
                    reasoning_effort=args.reasoning_effort,
                    n_stages=args.stages,
                    prune_threshold_tokens=args.prune_threshold,
                    timeout_s=args.timeout,
                )
            )
            records.append(rec)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            print(
                f"  {'PASS' if rec.passed else 'FAIL'} | turns={rec.turns} tools={rec.tool_calls} "
                f"peak_ctx={rec.peak_context_tokens:,} final_ctx={rec.final_context_tokens:,} "
                f"edits={rec.transcript_edits} ctx={rec.ctx_invocations} mem={rec.mem_invocations} "
                f"recall={rec.recall_hits}/{rec.recall_total} in={rec.input_tokens:,} cache={100*rec.cache_hit_rate:.1f}% "
                f"${rec.cost_usd:.4f} ({rec.wall_s:.1f}s)",
                file=sys.stderr,
                flush=True,
            )

    print(f"\nSaved {len(records)} long-horizon trials -> {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
