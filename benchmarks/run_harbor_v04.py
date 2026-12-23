"""Clean local Harbor benchmark launcher for Ticket 19.

Reads API keys silently from `~/.btr/auth.json` into subprocess `env` (never logs or passes keys on CLI)
and invokes `harbor run` cleanly for `btr-http`, `btr-agy`, `terminus-2`, and `mini-swe-agent`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from benchmarks.export_harbor import export_harbor_job
from btr.auth import resolve_api_key
from btr.models import resolve_model_spec

REPO_ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = REPO_ROOT / "benchmarks" / ".cache" / "jobs"


def _build_litellm_model_info(provider: str, model: str) -> dict[str, Any]:
    spec = resolve_model_spec(provider, model)
    return {
        "max_input_tokens": spec.context_window or 1_048_576,
        "max_output_tokens": spec.max_tokens or 65_536,
        "input_cost_per_token": spec.cost.input / 1_000_000.0,
        "output_cost_per_token": spec.cost.output / 1_000_000.0,
        "cache_read_input_token_cost": spec.cost.cache_read / 1_000_000.0,
        "litellm_provider": "openai",
        "mode": "chat",
    }


def build_harbor_command(
    *,
    harness: str,
    provider: str,
    model: str,
    dataset_path: Path,
    task_names: list[str],
    job_name: str,
    n_concurrent: int = 2,
    reasoning_effort: str | None = "low",
    timeout_multiplier: float = 1.0,
) -> tuple[list[str], dict[str, str]]:
    spec = resolve_model_spec(provider, model)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")

    cmd: list[str] = [
        "harbor",
        "run",
        "--path",
        str(dataset_path),
        "--jobs-dir",
        str(JOBS_DIR),
        "--job-name",
        job_name,
        "--n-concurrent",
        str(n_concurrent),
        "--timeout-multiplier",
        str(timeout_multiplier),
    ]
    for tn in task_names:
        cmd.extend(["--include-task-name", tn])

    if harness == "btr-http":
        key = resolve_api_key(provider, extra_env_vars=spec.env_vars)
        if not key:
            raise RuntimeError(f"Missing API key for provider {provider!r}")
        cmd.extend(
            [
                "--agent",
                "benchmarks.harbor_agents:BtrHttpHarborAgent",
                "--model",
                f"{provider}/{model}",
            ]
        )
        if reasoning_effort:
            cmd.extend(["--ak", f"reasoning_effort={reasoning_effort}"])
        if spec.base_url:
            cmd.extend(["--ak", f"api_base={spec.base_url}"])
    elif harness == "btr-agy":
        agy_model = f"{model}-{reasoning_effort}" if reasoning_effort and not model.endswith(f"-{reasoning_effort}") else model
        cmd.extend(
            [
                "--agent",
                "benchmarks.harbor_agents:BtrLinuxAgyAgent",
                "--model",
                agy_model,
            ]
        )
    elif harness == "terminus-2":
        key = resolve_api_key(provider, extra_env_vars=spec.env_vars)
        if not key:
            raise RuntimeError(f"Missing API key for provider {provider!r}")
        env["OPENAI_API_KEY"] = key
        env["OPENAI_BASE_URL"] = spec.base_url
        env["OPENAI_API_BASE"] = spec.base_url
        # LiteLLM routes openai/<slug> cleanly to any OpenAI-compatible api_base!
        litellm_model = f"openai/{model}"
        model_info = _build_litellm_model_info(provider, model)
        cmd.extend(
            [
                "--agent",
                "terminus-2",
                "--model",
                litellm_model,
                "--ak",
                f"api_base={spec.base_url}",
                "--ak",
                f"model_info={json.dumps(model_info, separators=(',', ':'))}",
                "--ak",
                "max_turns=80",
            ]
        )
        if reasoning_effort:
            cmd.extend(["--ak", f"reasoning_effort={reasoning_effort}"])
    elif harness == "mini-swe-agent":
        key = resolve_api_key(provider, extra_env_vars=spec.env_vars)
        if not key:
            raise RuntimeError(f"Missing API key for provider {provider!r}")
        env["OPENAI_API_KEY"] = key
        env["OPENAI_BASE_URL"] = spec.base_url
        env["OPENAI_API_BASE"] = spec.base_url
        litellm_model = f"openai/{model}"
        model_info = _build_litellm_model_info(provider, model)
        reg_json = json.dumps({litellm_model: model_info}, separators=(",", ":"))
        cmd.extend(
            [
                "--agent",
                "mini-swe-agent",
                "--model",
                litellm_model,
                "--ak",
                f"base_url={spec.base_url}",
                "--ak",
                f"litellm_model_registry={reg_json}",
            ]
        )
        if reasoning_effort:
            cmd.extend(["--ak", f"reasoning_effort={reasoning_effort}"])
    else:
        raise ValueError(f"Unsupported harness {harness!r}")

    return cmd, env


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run a Harbor benchmark job and export canonical JSONL telemetry.")
    p.add_argument("--harness", required=True, choices=("btr-http", "btr-agy", "terminus-2", "mini-swe-agent"))
    p.add_argument("--provider", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--tasks", required=True, help="Comma-separated task names or @file listing one task per line")
    p.add_argument("--job-name", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-concurrent", type=int, default=2)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--timeout-multiplier", type=float, default=1.0)
    args = p.parse_args(argv)

    if args.tasks.startswith("@"):
        task_names = [
            ln.strip()
            for ln in Path(args.tasks[1:]).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
    else:
        task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]

    effort = None if args.reasoning_effort in ("", "default") else args.reasoning_effort
    cmd, env = build_harbor_command(
        harness=args.harness,
        provider=args.provider,
        model=args.model,
        dataset_path=Path(args.dataset).resolve(),
        task_names=task_names,
        job_name=args.job_name,
        n_concurrent=args.n_concurrent,
        reasoning_effort=effort,
        timeout_multiplier=args.timeout_multiplier,
    )
    print(f"Launching Harbor job `{args.job_name}`: {args.harness} on {args.provider}/{args.model} ({len(task_names)} tasks)...", file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, env=env)
    job_dir = JOBS_DIR / args.job_name
    if job_dir.is_dir():
        recs = export_harbor_job(
            job_dir,
            suite=args.suite,
            out_jsonl=Path(args.out),
            harness_override=args.harness,
            model_override=f"{args.provider}/{args.model}",
        )
        passed = sum(1 for r in recs if r["passed"])
        tot_cost = sum(r["cost_usd"] for r in recs)
        avg_wall = sum(r["wall_s"] for r in recs) / len(recs) if recs else 0.0
        print(
            f"Exported {len(recs)} trials -> {args.out}: {passed}/{len(recs)} passed | avg_wall={avg_wall:.1f}s | total_cost=${tot_cost:.4f}",
            file=sys.stderr,
            flush=True,
        )
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
