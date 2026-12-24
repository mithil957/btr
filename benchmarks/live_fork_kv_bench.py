"""Live production-API benchmark verifying Turn-1 KV-cache hit rates on forked children and warm-merged parents.

Runs an isolated temp git repo + temp BTR_HOME against live provider APIs (`deepseek`, `gemini`, `openai`)
and compares provider-reported `cached_tokens / input_tokens` across:
  1. Parent Turn 2 (warm single-session reference)
  2. Cache-preserving `--worktree` fanout (`btr fanout --worktree --race --verify "pytest -q"`)
  3. Cache-preserving `--readonly` scout (`btr fork --readonly --run ...`)
  4. Uncached baseline (`btr fork --no-cache --worktree --run ...`)
  5. Warm append-only merge (`btr merge --mode pruned`) + Parent Turn T+1
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from btr.auth import resolve_api_key
from btr.models import resolve_model_spec


def _provider_env_var(provider: str) -> str:
    return {
        "deepseek": "DEEPSEEK_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "google": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "meta": "META_API_KEY",
    }.get(provider.lower(), f"{provider.upper()}_API_KEY")


def _make_sample_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "src").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "docs").mkdir()

    # Create ~24 KB of deterministic realistic documentation + code so the parent session
    # clears every provider's implicit KV-cache minimum threshold (64 / 1024 / 2048 tokens).
    sections = []
    for i in range(1, 25):
        sections.append(
            f"## Module Spec {i:02d}: Ledger Reconciliation Pipeline\n"
            f"- Rule {i}.1: Every invoice line item must normalize currency codes to ISO-4217 uppercase before rounding.\n"
            f"- Rule {i}.2: Discount buckets apply in strict precedence order: contractual_tier -> seasonal_promo -> manual_override.\n"
            f"- Rule {i}.3: Tax-exempt entities retain line-level audit hashes (`sha256(sku|qty|unit_cents|tier)`) for batch {i:02d}.\n"
            f"- Rule {i}.4: Rounding uses half-to-even in minor units (cents) only after summing identical tax jurisdictions.\n"
            f"- Rule {i}.5: Overflow guard requires total_cents <= 10**12 and unit_cents >= 0 for partition P{i:02d}.\n"
        )
    (repo_dir / "docs" / "spec.md").write_text("\n".join(sections), encoding="utf-8")

    (repo_dir / "src" / "pricing.py").write_text(
        '''"""Minimal pricing engine with an intentional bug for verified speculative race testing."""
from __future__ import annotations


def compute_invoice_total(items: list[tuple[int, int]], discount_pct: int = 0) -> int:
    """Return total in cents after integer percentage discount (half-to-even rounding).

    Each item is (qty, unit_cents).
    BUG: currently ignores discount_pct and uses wrong negative-qty guard.
    """
    subtotal = 0
    for qty, unit_cents in items:
        if qty < 0 or unit_cents < 0:
            raise ValueError("negative quantity or price")
        subtotal += qty * unit_cents
    # Intentional bug: forgot to apply discount_pct!
    return subtotal
''',
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_pricing.py").write_text(
        '''from src.pricing import compute_invoice_total


def test_no_discount() -> None:
    assert compute_invoice_total([(2, 500), (1, 250)], discount_pct=0) == 1250


def test_ten_percent_discount() -> None:
    assert compute_invoice_total([(4, 250)], discount_pct=10) == 900


def test_rounding_half_to_even() -> None:
    # 105 * 10% = 10.5 -> bankers round to 10 -> 105 - 10 = 95 (or round(105 * 0.9) = round(94.5) = 94)
    # Use clean exact numbers for unambiguous verifier:
    assert compute_invoice_total([(3, 300)], discount_pct=20) == 720
    assert compute_invoice_total([(1, 1000)], discount_pct=25) == 750
''',
        encoding="utf-8",
    )

    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "bench@btr.local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "btr-bench"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo_dir, check=True)


_HARNESS_TURN_RE = re.compile(
    r"\[btr\]\s+turn\s+(\d+)\s+\|\s+context\s+([\d,]+)\s+tokens\s+\|\s+total in\s+([\d,]+)\s+\(cached\s+([\d,]+)(?:,\s*\d+%)?\)\s+out\s+([\d,]+)"
)


def _read_session_turns(
    home: Path,
    session_id: str,
    *,
    base_in: int = 0,
    base_cached: int = 0,
    base_out: int = 0,
) -> list[dict[str, Any]]:
    log_path = home / "sessions" / session_id / "log" / "harness.log"
    out: list[dict[str, Any]] = []
    if not log_path.is_file():
        return out
    prev_in = base_in
    prev_cached = base_cached
    prev_out = base_out
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m = _HARNESS_TURN_RE.search(line)
        if not m:
            continue
        turn_no = int(m.group(1))
        ctx_tok = int(m.group(2).replace(",", ""))
        cum_in = int(m.group(3).replace(",", ""))
        cum_cached = int(m.group(4).replace(",", ""))
        cum_out = int(m.group(5).replace(",", ""))
        # Note: forked sessions start with fresh SessionUsage (0), whereas resumed sessions
        # accumulate monotonically across runs. Handle counter reset safely if cum_in < prev_in.
        if cum_in < prev_in:
            prev_in = prev_cached = prev_out = 0
        delta_in = max(0, cum_in - prev_in)
        delta_cached = max(0, cum_cached - prev_cached)
        delta_out = max(0, cum_out - prev_out)
        prev_in, prev_cached, prev_out = cum_in, cum_cached, cum_out
        out.append(
            {
                "turn": turn_no,
                "context_tokens": ctx_tok,
                "input_tokens": delta_in,
                "cached_tokens": delta_cached,
                "output_tokens": delta_out,
                "cum_input": cum_in,
                "cum_cached": cum_cached,
                "cum_output": cum_out,
                "cache_pct": round(100.0 * delta_cached / max(1, delta_in), 1),
            }
        )
    return out


def _run_btr(cmd: list[str], *, cwd: Path, env: dict[str, str], timeout_s: int = 180) -> dict[str, Any]:
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "btr", *cmd],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    dt = round(time.monotonic() - t0, 2)
    parsed: Any = None
    stdout = proc.stdout.strip()
    if stdout:
        try:
            parsed = json.loads(stdout)
        except json.JSONDecodeError:
            # Handle trailing/leading log lines if any
            for line in reversed(stdout.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        parsed = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        pass
    return {
        "rc": proc.returncode,
        "wall_s": dt,
        "json": parsed,
        "stdout": stdout[:400],
        "stderr": proc.stderr.strip()[:400],
    }


def run_provider_benchmark(provider: str, model: str, reasoning_effort: str | None) -> dict[str, Any]:
    spec = resolve_model_spec(provider, model)
    api_key = resolve_api_key(provider, extra_env_vars=spec.env_vars)
    if not api_key:
        raise RuntimeError(f"Missing API key for provider {provider!r}")

    with tempfile.TemporaryDirectory(prefix=f"btr_live_kv_{provider}_") as td:
        root = Path(td)
        home = root / "btr_home"
        home.mkdir()
        repo = root / "repo"
        _make_sample_repo(repo)

        cfg_lines = [
            f'provider = "{provider}"',
            'shell = "bash"',
            f'model = "{model}"',
            "max_turns = 12",
            "cleanup_sessions = false",
            "show_thinking = false",
        ]
        if reasoning_effort:
            cfg_lines.append(f'reasoning_effort = "{reasoning_effort}"')
        (home / "config.toml").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

        env = dict(os.environ)
        env["BTR_HOME"] = str(home)
        env[_provider_env_var(provider)] = api_key
        if spec.base_url:
            if provider == "deepseek":
                env["DEEPSEEK_BASE_URL"] = spec.base_url
            elif provider == "openai":
                env["OPENAI_BASE_URL"] = spec.base_url

        base_flags = ["--home", str(home), "--provider", provider, "--model", model]
        if reasoning_effort:
            base_flags.extend(["--reasoning-effort", reasoning_effort])

        # 1. Warm parent session: read full spec + code + tests into context
        r_p1 = _run_btr(
            [
                *base_flags,
                "--no-cleanup",
                "--json",
                "--quiet",
                "-p",
                "Read docs/spec.md, src/pricing.py, and tests/test_pricing.py in one shell command (`cat docs/spec.md src/pricing.py tests/test_pricing.py`), then summarize the bug in 2 sentences. Do not edit any files yet.",
            ],
            cwd=repo,
            env=env,
        )
        assert r_p1["rc"] == 0 and isinstance(r_p1["json"], dict), f"Parent turn 1 failed: {r_p1}"
        parent_id = r_p1["json"]["session_id"]

        # Parent Turn 2 (confirm parent warm baseline KV cache hit on this provider)
        r_p2 = _run_btr(
            [
                *base_flags,
                "--session",
                parent_id,
                "--no-cleanup",
                "--json",
                "--quiet",
                "-p",
                "Reply with ONLY the word READY (no shell calls).",
            ],
            cwd=repo,
            env=env,
        )
        assert r_p2["rc"] == 0, f"Parent turn 2 failed: {r_p2}"

        parent_turns_pre = _read_session_turns(home, parent_id)
        p_base_in = parent_turns_pre[-1]["cum_input"] if parent_turns_pre else 0
        p_base_cached = parent_turns_pre[-1]["cum_cached"] if parent_turns_pre else 0
        p_base_out = parent_turns_pre[-1]["cum_output"] if parent_turns_pre else 0

        # 2. Arm A: Cache-preserving `--worktree` fanout with real `--verify` race!
        r_fan = _run_btr(
            [
                "--home",
                str(home),
                "fanout",
                parent_id,
                "--worktree",
                "--race",
                "--verify",
                f"{sys.executable} -m pytest -q",
                "-p",
                "Fix the discount bug in src/pricing.py using integer math (`subtotal - (subtotal * discount_pct) // 100` or exact rounding) so pytest passes. Reply DONE.",
                "-p",
                "Fix the discount bug in src/pricing.py using `Decimal` or `round` so pytest passes. Reply DONE.",
                "--git-apply",
                "--cleanup-worktree",
                "--cleanup-losers",
                "--max-turns",
                "10",
                "--json",
            ],
            cwd=repo,
            env=env,
            timeout_s=240,
        )
        fan_data = r_fan["json"] if isinstance(r_fan["json"], dict) else {}
        fan_branches = fan_data.get("results") or []
        fan_child_cache = []
        winner_id = fan_data.get("winner_session_id")
        for b in fan_branches:
            bid = b.get("session_id")
            if bid:
                turns = _read_session_turns(home, bid, base_in=p_base_in, base_cached=p_base_cached, base_out=p_base_out)
                fan_child_cache.append(
                    {
                        "session_id": bid,
                        "status": b.get("status"),
                        "verified": b.get("verify_passed"),
                        "turn1": turns[0] if turns else None,
                    }
                )

        # Verify repo tests pass after --git-apply!
        verify_post = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=repo, capture_output=True, text=True
        )

        # 3. Arm B: Cache-preserving `--readonly` scout
        r_ro = _run_btr(
            [
                "--home",
                str(home),
                "fork",
                parent_id,
                "--readonly",
                "--run",
                "Without running shell commands, list the 3 discount precedence tiers from docs/spec.md in one short line.",
                "--max-turns",
                "2",
                "--json",
            ],
            cwd=repo,
            env=env,
        )
        ro_id = (r_ro["json"] or {}).get("session_id") if isinstance(r_ro["json"], dict) else None
        ro_turns = _read_session_turns(home, ro_id, base_in=p_base_in, base_cached=p_base_cached, base_out=p_base_out) if ro_id else []

        # 4. Arm C: Uncached baseline (`--no-cache --worktree`)
        r_nc = _run_btr(
            [
                "--home",
                str(home),
                "fork",
                parent_id,
                "--no-cache",
                "--worktree",
                "--run",
                "Without running shell commands, list the 3 discount precedence tiers from docs/spec.md in one short line.",
                "--max-turns",
                "2",
                "--json",
            ],
            cwd=repo,
            env=env,
        )
        nc_id = (r_nc["json"] or {}).get("session_id") if isinstance(r_nc["json"], dict) else None
        nc_turns = _read_session_turns(home, nc_id, base_in=p_base_in, base_cached=p_base_cached, base_out=p_base_out) if nc_id else []

        # 5. Arm D: Warm append-only merge (`--mode pruned`) + Parent Turn T+1
        merge_target = winner_id or ro_id
        r_merge = None
        parent_post_merge_turn = None
        if merge_target:
            r_merge = _run_btr(
                ["--home", str(home), "merge", merge_target, "--mode", "pruned", "--json"],
                cwd=repo,
                env=env,
            )
            r_p3 = _run_btr(
                [
                    *base_flags,
                    "--session",
                    parent_id,
                    "--no-cleanup",
                    "--json",
                    "--quiet",
                    "-p",
                    "Confirm you see the merged branch result. Reply CONFIRMED (no shell calls).",
                ],
                cwd=repo,
                env=env,
            )
            if r_p3["rc"] == 0:
                all_p_turns = _read_session_turns(home, parent_id)
                if len(all_p_turns) > len(parent_turns_pre):
                    parent_post_merge_turn = all_p_turns[-1]

        return {
            "provider": provider,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "parent_id": parent_id,
            "parent_turns_pre": parent_turns_pre,
            "fanout_worktree_race": {
                "rc": r_fan["rc"],
                "wall_s": r_fan["wall_s"],
                "winner_session_id": winner_id,
                "git_applied": bool(fan_data.get("git_integration")),
                "repo_pytest_after_apply_rc": verify_post.returncode,
                "children": fan_child_cache,
            },
            "readonly_scout_cache_preserving": {
                "rc": r_ro["rc"],
                "session_id": ro_id,
                "turn1": ro_turns[0] if ro_turns else None,
            },
            "uncached_baseline_no_cache": {
                "rc": r_nc["rc"],
                "session_id": nc_id,
                "turn1": nc_turns[0] if nc_turns else None,
            },
            "warm_append_only_merge": {
                "merged_branch": merge_target,
                "merge_rc": r_merge["rc"] if r_merge else None,
                "parent_next_turn": parent_post_merge_turn,
            },
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live production-API fork/merge KV-cache benchmark.")
    ap.add_argument(
        "--targets",
        default="deepseek/deepseek-flash:low,gemini/gemini-4-hydrogen:low",
        help="Comma-separated provider/model[:effort] targets",
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    results = []
    for raw in [t.strip() for t in args.targets.split(",") if t.strip()]:
        effort = None
        if ":" in raw:
            raw, effort = raw.rsplit(":", 1)
        prov, model = raw.split("/", 1)
        print(f"Running live KV-cache benchmark on {prov}/{model} (effort={effort})...", file=sys.stderr, flush=True)
        res = run_provider_benchmark(prov, model, effort)
        results.append(res)

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    for res in results:
        print(f"\n=== {res['provider']}/{res['model']} (effort={res['reasoning_effort']}) ===")
        p_pre = res["parent_turns_pre"]
        if p_pre:
            last_p = p_pre[-1]
            print(f"  Parent warm reference (Turn {last_p['turn']}): {last_p['cache_pct']:5.1f}% cached ({last_p['cached_tokens']}/{last_p['input_tokens']} tok)")
        fan = res["fanout_worktree_race"]
        print(f"  Fanout --worktree --race --verify: wall={fan['wall_s']}s winner={fan['winner_session_id']} git_applied={fan['git_applied']} post_pytest_rc={fan['repo_pytest_after_apply_rc']}")
        for c in fan["children"]:
            t1 = c["turn1"]
            t1_s = f"{t1['cache_pct']:5.1f}% cached ({t1['cached_tokens']}/{t1['input_tokens']} tok)" if t1 else "no turn recorded"
            print(f"    child {c['session_id']} [{c['status']}, verified={c['verified']}] Turn 1: {t1_s}")
        ro = res["readonly_scout_cache_preserving"]["turn1"]
        if ro:
            print(f"  Fork --readonly (cache-preserving) Turn 1: {ro['cache_pct']:5.1f}% cached ({ro['cached_tokens']}/{ro['input_tokens']} tok)")
        nc = res["uncached_baseline_no_cache"]["turn1"]
        if nc:
            print(f"  Fork --no-cache (uncached base)   Turn 1: {nc['cache_pct']:5.1f}% cached ({nc['cached_tokens']}/{nc['input_tokens']} tok)")
        wm = res["warm_append_only_merge"]["parent_next_turn"]
        if wm:
            print(f"  Parent after --mode pruned merge  Turn {wm['turn']}: {wm['cache_pct']:5.1f}% cached ({wm['cached_tokens']}/{wm['input_tokens']} tok)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
