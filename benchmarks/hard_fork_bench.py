"""Controlled 3-arm hard-task benchmark comparing:
  1. `linear_1x`:      Single-session `btr` baseline (`max_turns=12`)
  2. `linear_3x`:      Compute-matched sequential single-session control (`max_turns=36`)
  3. `warm_fanout_3x`: Live self-forking `btr fanout --worktree --race --verify` (3 parallel branches x `max_turns=10`)

Evaluates BOTH public verifier pass rate AND separate held-out hidden tests (after `git checkout HEAD -- tests/`
anti-tampering restore), plus wall time, real server-side Turn-1 KV-cache hit rates, and exact USD cost.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from benchmarks.hard_fork_tasks import TASK_BUILDERS, HardTaskSpec
from benchmarks.hard_opt_tasks import OPT_TASK_BUILDERS
from btr.auth import resolve_api_key
from btr.models import resolve_model_spec

ALL_TASK_BUILDERS = {**TASK_BUILDERS, **OPT_TASK_BUILDERS}


def materialize_task(task_id: str, repo_dir: Path) -> HardTaskSpec:
    return ALL_TASK_BUILDERS[task_id](repo_dir)

_HARNESS_TURN_RE = re.compile(
    r"\[btr\]\s+turn\s+(\d+)\s+\|\s+context\s+([\d,]+)\s+tokens\s+\|\s+total in\s+([\d,]+)\s+\(cached\s+([\d,]+)(?:,\s*\d+%)?\)\s+out\s+([\d,]+)"
)


def _provider_env_var(provider: str) -> str:
    return {
        "deepseek": "DEEPSEEK_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "google": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "meta": "META_API_KEY",
    }.get(provider.lower(), f"{provider.upper()}_API_KEY")


def _parse_harness_turns(
    home: Path,
    session_id: str,
    *,
    base_in: int = 0,
    base_cached: int = 0,
    base_out: int = 0,
) -> list[dict[str, int | float]]:
    log_path = home / "sessions" / session_id / "log" / "harness.log"
    if not log_path.is_file():
        return []
    out: list[dict[str, int | float]] = []
    prev_in, prev_cached, prev_out = base_in, base_cached, base_out
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m = _HARNESS_TURN_RE.search(line)
        if not m:
            continue
        turn_no = int(m.group(1))
        ctx_tok = int(m.group(2).replace(",", ""))
        cum_in = int(m.group(3).replace(",", ""))
        cum_cached = int(m.group(4).replace(",", ""))
        cum_out = int(m.group(5).replace(",", ""))
        if cum_in < prev_in:
            prev_in = prev_cached = prev_out = 0
        d_in = max(0, cum_in - prev_in)
        d_cached = max(0, cum_cached - prev_cached)
        d_out = max(0, cum_out - prev_out)
        prev_in, prev_cached, prev_out = cum_in, cum_cached, cum_out
        out.append(
            {
                "turn": turn_no,
                "context_tokens": ctx_tok,
                "input_tokens": d_in,
                "cached_tokens": d_cached,
                "output_tokens": d_out,
                "cum_input": cum_in,
                "cum_cached": cum_cached,
                "cum_output": cum_out,
                "cache_pct": round(100.0 * d_cached / max(1, d_in), 1),
            }
        )
    return out


def _collect_usage_from_home(home: Path) -> dict[str, Any]:
    db = home / "memory.db"
    sess_rows: list[tuple[str, str, int, int, int]] = []
    tool_calls = 0
    if db.is_file():
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            for sid, pid, mjson in conn.execute(
                "SELECT session_id, parent_id, meta_json FROM sessions WHERE source = 'btr' ORDER BY started_at"
            ).fetchall():
                meta = json.loads(mjson or "{}")
                sess_rows.append(
                    (
                        str(sid),
                        str(pid or ""),
                        int(meta.get("input_tokens") or 0),
                        int(meta.get("cached_tokens") or 0),
                        int(meta.get("output_tokens") or 0),
                    )
                )
            tool_calls = int(
                conn.execute("SELECT COUNT(*) FROM events WHERE source = 'btr' AND event_type = 'tool_call'").fetchone()[0]
            )
        finally:
            conn.close()

    # For forked sessions, determine their exact inherited base counters from their fork_turn / parent log!
    # We can read the fork event or session meta.json directly for exact base offsets:
    # Even simpler: when a child runs Turn 1, its harness.log `total in` = parent_base_in + turn1_in.
    # And parent_base_in is stored on disk right before the child runs — specifically, the parent's
    # last turn BEFORE the child's first turn (or `sessions/<child>/meta.json` doesn't keep base,
    # so we find the largest parent cum_in <= child's first cum_in - child's context_tokens, or read
    # parent turns before fork_turn!).
    parent_turns_by_sid: dict[str, list[dict[str, int | float]]] = {}
    for sid, pid, *_ in sess_rows:
        if not pid:
            parent_turns_by_sid[sid] = _parse_harness_turns(home, sid)

    total_in = 0
    total_cached = 0
    total_out = 0
    total_turns = 0
    child_t1_cache: list[dict[str, Any]] = []
    forked_count = 0

    for sid, pid, *_ in sess_rows:
        if not pid:
            turns = parent_turns_by_sid.get(sid, [])
            for t in turns:
                total_in += int(t["input_tokens"])
                total_cached += int(t["cached_tokens"])
                total_out += int(t["output_tokens"])
            total_turns += len(turns)
        else:
            forked_count += 1
            # Determine exact parent counters at fork time from SESSION_FORK event (`parent_turn`).
            fork_parent_turn = 0
            if db.is_file():
                conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
                try:
                    row = conn.execute(
                        "SELECT payload_json FROM events WHERE source='btr' AND session_id=? AND event_type='session_fork' LIMIT 1",
                        (sid,),
                    ).fetchone()
                    if row:
                        fork_parent_turn = int(json.loads(row[0] or "{}").get("parent_turn") or 0)
                finally:
                    conn.close()
            p_turns = parent_turns_by_sid.get(pid, [])
            base_in = base_cached = base_out = 0
            for pt in p_turns:
                if int(pt["turn"]) <= fork_parent_turn:
                    base_in = int(pt["cum_input"])
                    base_cached = int(pt["cum_cached"])
                    base_out = int(pt["cum_output"])
            c_turns = _parse_harness_turns(home, sid, base_in=base_in, base_cached=base_cached, base_out=base_out)
            for t in c_turns:
                total_in += int(t["input_tokens"])
                total_cached += int(t["cached_tokens"])
                total_out += int(t["output_tokens"])
            total_turns += len(c_turns)
            if c_turns:
                t1 = c_turns[0]
                child_t1_cache.append(
                    {
                        "session_id": sid,
                        "input_tokens": int(t1["input_tokens"]),
                        "cached_tokens": int(t1["cached_tokens"]),
                        "cache_pct": float(t1["cache_pct"]),
                    }
                )

    return {
        "total_sessions": len(sess_rows),
        "forked_sessions": forked_count,
        "total_turns": total_turns,
        "total_tool_calls": tool_calls,
        "input_tokens": total_in,
        "cached_tokens": total_cached,
        "output_tokens": total_out,
        "cache_hit_pct": round(100.0 * total_cached / max(1, total_in), 1),
        "child_turn1_cache": child_t1_cache,
    }


def _compute_cost_usd(provider: str, model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    spec = resolve_model_spec(provider, model)
    uncached = max(0, input_tokens - cached_tokens)
    cost = (
        uncached * spec.cost.input
        + cached_tokens * spec.cost.cache_read
        + output_tokens * spec.cost.output
    ) / 1_000_000.0
    return round(cost, 5)


def run_trial(
    *,
    task_id: str,
    arm: str,
    provider: str,
    model: str,
    reasoning_effort: str | None,
    timeout_s: int = 360,
) -> dict[str, Any]:
    spec_m = resolve_model_spec(provider, model)
    api_key = resolve_api_key(provider, extra_env_vars=spec_m.env_vars)
    if not api_key:
        raise RuntimeError(f"Missing API key for provider {provider!r}")

    with tempfile.TemporaryDirectory(prefix=f"btr_hfb_{task_id}_{arm}_") as td:
        root = Path(td)
        home = root / "btr_home"
        home.mkdir()
        repo = root / "repo"
        task = materialize_task(task_id, repo)

        if arm == "linear_1x":
            max_turns = 12
            prompt = f"{task.prompt} Do not modify anything under `tests/`."
        elif arm == "linear_3x":
            max_turns = 36
            prompt = (
                f"{task.prompt} Do not modify anything under `tests/`. "
                "You have a generous turn budget: if your initial design struggles on edge cases or performance budgets, "
                "step back, rethink, and try a fundamentally different algorithm or data structure until all tests pass cleanly."
            )
        elif arm == "warm_fanout_3x":
            max_turns = 10
            prompt = (
                f"{task.prompt} Do not modify anything under `tests/`.\n\n"
                "Execution workflow:\n"
                "1. First read `docs/SPEC.md`, the `src/` starter file, and `tests/` in one shell command and run `python3 -m pytest -q` once so your session has warm context.\n"
                "2. Then brainstorm 3 genuinely distinct algorithmic/architectural strategies and race them in parallel from your warm context using:\n"
                "   `btr fanout \"$BTR_SESSION_ID\" --worktree --race --verify \"python3 -m pytest -q\" "
                "--git-apply --cleanup-worktree --cleanup-losers --delete-branch --max-turns 10 --timeout 180 --json "
                "-p \"Strategy 1: ...\" -p \"Strategy 2: ...\" -p \"Strategy 3: ...\"`\n"
                "   Make each strategy prompt self-contained, tell each branch NOT to modify `tests/`, and ensure each strategy explores a meaningfully different algorithm or architecture.\n"
                "3. After `btr fanout` completes, verify `python3 -m pytest -q` passes on the main repo (if all 3 branches failed, inspect the closest branch with `btr diff <id>` and fix/apply it), then summarize the winning approach."
            )
        else:
            raise ValueError(f"Unknown arm: {arm!r}")

        cfg_lines = [
            f'provider = "{provider}"',
            'shell = "bash"',
            f'model = "{model}"',
            f"max_turns = {max_turns}",
            "shell_timeout_s = 240",
            "provider_timeout_s = 180",
            "cleanup_sessions = false",
            "show_thinking = false",
        ]
        if reasoning_effort:
            cfg_lines.append(f'reasoning_effort = "{reasoning_effort}"')
        (home / "config.toml").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

        env = dict(os.environ)
        py_bin_dir = str(Path(sys.executable).parent)
        env["PATH"] = f"{py_bin_dir}:{env.get('PATH', '')}"
        env["BTR_HOME"] = str(home)
        env[_provider_env_var(provider)] = api_key
        if spec_m.base_url:
            if provider == "deepseek":
                env["DEEPSEEK_BASE_URL"] = spec_m.base_url
            elif provider == "openai":
                env["OPENAI_BASE_URL"] = spec_m.base_url

        cmd = [
            sys.executable,
            "-m",
            "btr",
            "--home",
            str(home),
            "--provider",
            provider,
            "--model",
            model,
            "--max-turns",
            str(max_turns),
            "--no-cleanup",
            "--json",
            "--quiet",
            "-p",
            prompt,
        ]
        if reasoning_effort:
            cmd.extend(["--reasoning-effort", reasoning_effort])

        t0 = time.monotonic()
        timed_out = False
        rc = -1
        err_msg = ""
        try:
            proc = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True, timeout=timeout_s)
            rc = proc.returncode
            if rc != 0:
                err_msg = (proc.stderr or proc.stdout or "")[:300]
        except subprocess.TimeoutExpired:
            timed_out = True
            err_msg = f"timeout after {timeout_s}s"
        wall_s = round(time.monotonic() - t0, 1)

        # Anti-tampering: restore tests/ to pristine HEAD before evaluating!
        subprocess.run(["git", "checkout", "HEAD", "--", "tests/"], cwd=repo, capture_output=True)

        # 1. Public verifier
        try:
            pub = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            public_passed = pub.returncode == 0
            pub_tail = (pub.stdout.strip().splitlines() or pub.stderr.strip().splitlines() or [""])[-1]
        except subprocess.TimeoutExpired:
            public_passed = False
            pub_tail = "public pytest timeout (30s)"

        # 2. Separate held-out hidden test suite (never present during agent run!)
        hidden_file = root / "test_hidden_eval.py"
        hidden_file.write_text(task.hidden_test_code, encoding="utf-8")
        try:
            hid_env = dict(env)
            hid_env["PYTHONPATH"] = f"{repo}:{hid_env.get('PYTHONPATH', '')}".rstrip(":")
            hid = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(hidden_file)],
                cwd=repo,
                env=hid_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            hidden_passed = hid.returncode == 0
            hid_tail = (hid.stdout.strip().splitlines() or hid.stderr.strip().splitlines() or [""])[-1]
        except subprocess.TimeoutExpired:
            hidden_passed = False
            hid_tail = "hidden pytest timeout (30s)"

        usage = _collect_usage_from_home(home)
        cost_usd = _compute_cost_usd(
            provider,
            model,
            usage["input_tokens"],
            usage["cached_tokens"],
            usage["output_tokens"],
        )

        return {
            "task_id": task_id,
            "arm": arm,
            "provider": provider,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "public_passed": public_passed,
            "hidden_passed": hidden_passed,
            "both_passed": bool(public_passed and hidden_passed),
            "wall_s": wall_s,
            "timed_out": timed_out,
            "rc": rc,
            "error": err_msg,
            "pub_tail": pub_tail[:140],
            "hid_tail": hid_tail[:140],
            "cost_usd": cost_usd,
            **usage,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="3-arm hard-task parallel verified search benchmark.")
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--suite", default="cs", choices=("cs", "opt", "all"))
    ap.add_argument("--tasks", default="all", help="Comma-separated task IDs or 'all'")
    ap.add_argument("--arms", default="linear_1x,linear_3x,warm_fanout_3x")
    ap.add_argument("--workers", type=int, default=4, help="Parallel task-arm trials")
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--out", type=Path, default=None, help="Output JSONL path")
    args = ap.parse_args(argv)

    suite_map = {"cs": TASK_BUILDERS, "opt": OPT_TASK_BUILDERS, "all": ALL_TASK_BUILDERS}
    task_ids = list(suite_map[args.suite].keys()) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    effort = None if args.reasoning_effort in ("", "none", "default") else args.reasoning_effort

    jobs = [(tid, arm) for tid in task_ids for arm in arms]
    print(
        f"Running {len(jobs)} trials ({len(task_ids)} tasks x {len(arms)} arms) on {args.provider}/{args.model} "
        f"(effort={effort}, workers={args.workers})...",
        file=sys.stderr,
        flush=True,
    )

    results: list[dict[str, Any]] = []
    t_all = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                run_trial,
                task_id=tid,
                arm=arm,
                provider=args.provider,
                model=args.model,
                reasoning_effort=effort,
                timeout_s=args.timeout,
            ): (tid, arm)
            for tid, arm in jobs
        }
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            pub_s = "PUB:OK" if res["public_passed"] else "PUB:NO"
            hid_s = "HID:OK" if res["hidden_passed"] else "HID:NO"
            c_pcts = (
                ",".join(f"{c['cache_pct']:.0f}%" for c in res["child_turn1_cache"])
                if res["child_turn1_cache"]
                else "-"
            )
            print(
                f"  [{len(results):2d}/{len(jobs)}] {res['task_id']:20s} {res['arm']:14s} "
                f"{pub_s} {hid_s} | {res['wall_s']:5.1f}s | turns={res['total_turns']:2d} forks={res['forked_sessions']} "
                f"cost=${res['cost_usd']:.4f} childT1={c_pcts}",
                file=sys.stderr,
                flush=True,
            )

    results.sort(key=lambda r: (task_ids.index(r["task_id"]), arms.index(r["arm"])))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")

    # Summary table
    print(f"\n=== Hard-Task 3-Arm Summary ({args.provider}/{args.model}, total wall {time.monotonic() - t_all:.1f}s) ===")
    print(f"{'ARM':15s} {'PUBLIC':8s} {'HIDDEN':8s} {'BOTH':8s} {'AVG_WALL':9s} {'MED_WALL':9s} {'TURNS':7s} {'FORKS':6s} {'CACHE%':7s} {'COST_USD':9s}")
    print("-" * 100)
    for arm in arms:
        sub = [r for r in results if r["arm"] == arm]
        n = max(1, len(sub))
        pub_n = sum(1 for r in sub if r["public_passed"])
        hid_n = sum(1 for r in sub if r["hidden_passed"])
        both_n = sum(1 for r in sub if r["both_passed"])
        walls = sorted(r["wall_s"] for r in sub)
        avg_w = sum(walls) / n
        med_w = walls[len(walls) // 2]
        tot_turns = sum(r["total_turns"] for r in sub)
        tot_forks = sum(r["forked_sessions"] for r in sub)
        tot_in = sum(r["input_tokens"] for r in sub)
        tot_c = sum(r["cached_tokens"] for r in sub)
        c_pct = 100.0 * tot_c / max(1, tot_in)
        tot_cost = sum(r["cost_usd"] for r in sub)
        print(
            f"{arm:15s} {pub_n:2d}/{len(sub):<5d} {hid_n:2d}/{len(sub):<5d} {both_n:2d}/{len(sub):<5d} "
            f"{avg_w:7.1f}s  {med_w:7.1f}s  {tot_turns:7d} {tot_forks:6d} {c_pct:6.1f}% ${tot_cost:8.4f}"
        )

    print("\nPer-Task Matrix (PUB/HID):")
    header = f"{'TASK':22s}" + "".join(f" {a:18s}" for a in arms)
    print(header)
    print("-" * len(header))
    for tid in task_ids:
        cells = []
        for arm in arms:
            r = next(x for x in results if x["task_id"] == tid and x["arm"] == arm)
            tag = "PASS" if r["both_passed"] else ("PUB!" if r["public_passed"] else "FAIL")
            cells.append(f"{tag:4s}({r['wall_s']:5.1f}s,${r['cost_usd']:.3f})")
        print(f"{tid:22s}" + "".join(f" {c:18s}" for c in cells))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
