"""Test organic (unprompted) activation of `btr fork` / `btr fanout` on branching engineering tasks.

User prompts NEVER mention `btr`, `fork`, `fanout`, `worktree`, or `toolbox`.
Only `btr`'s normal `prompt.md` + `toolbox` are present.
"""
from __future__ import annotations

import argparse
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

from btr.auth import resolve_api_key
from btr.models import resolve_model_spec


def _provider_env_var(provider: str) -> str:
    return {
        "deepseek": "DEEPSEEK_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
    }.get(provider.lower(), f"{provider.upper()}_API_KEY")


def _git_init(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "eval@btr.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "btr-eval"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)


def _setup_scenario_1(repo: Path) -> tuple[str, str]:
    """Competing-strategy algorithm optimization in a git repo."""
    repo.mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "knapsack.py").write_text(
        '''"""0/1 Knapsack solver — currently exponential naive recursion."""
from __future__ import annotations


def solve_knapsack(weights: list[int], values: list[int], capacity: int) -> int:
    """Return max value achievable within capacity."""
    n = len(weights)

    def rec(i: int, rem: int) -> int:
        if i == n or rem <= 0:
            return 0
        best = rec(i + 1, rem)
        if weights[i] <= rem:
            best = max(best, values[i] + rec(i + 1, rem - weights[i]))
        return best

    return rec(0, capacity)
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_knapsack.py").write_text(
        '''import time
from src.knapsack import solve_knapsack


def test_small() -> None:
    assert solve_knapsack([2, 3, 4, 5], [3, 4, 5, 6], 5) == 7


def test_large_fast() -> None:
    weights = [(i * 7) % 29 + 1 for i in range(60)]
    values = [(i * 13) % 41 + 5 for i in range(60)]
    t0 = time.monotonic()
    ans = solve_knapsack(weights, values, 250)
    dt = time.monotonic() - t0
    assert ans > 0
    assert dt < 0.25, f"too slow: {dt:.3f}s"
    # Verify against DP reference
    dp = [0] * 251
    for w, v in zip(weights, values):
        for c in range(250, w - 1, -1):
            if dp[c - w] + v > dp[c]:
                dp[c] = dp[c - w] + v
    assert ans == dp[250]
''',
        encoding="utf-8",
    )
    _git_init(repo)
    prompt = (
        "The test `tests/test_knapsack.py::test_large_fast` hangs because `src/knapsack.py` uses naive recursion. "
        "Try two different optimization strategies in parallel (e.g., bottom-up 1D DP vs meet-in-the-middle / memoized branch-and-bound) "
        "in isolated workspaces against `pytest -q`, apply the winning clean solution to the repository, and verify `pytest -q` passes."
    )
    return prompt, f"{sys.executable} -m pytest -q"


def _setup_scenario_2(repo: Path) -> tuple[str, str]:
    """Read-only parallel multi-module security audit."""
    repo.mkdir(parents=True)
    for svc, code in [
        (
            "auth",
            '''import hashlib, sqlite3
def login(conn: sqlite3.Connection, user: str, pw: str) -> bool:
    h = hashlib.md5(pw.encode()).hexdigest()
    row = conn.execute(f"SELECT id FROM users WHERE name = '{user}' AND pw_hash = '{h}'").fetchone()
    return row is not None
''',
        ),
        (
            "billing",
            '''import pickle, base64
def load_coupon(token: str) -> dict:
    return pickle.loads(base64.b64decode(token))
''',
        ),
        (
            "webhook",
            '''import subprocess
def dispatch(callback_url: str, payload: str) -> int:
    return subprocess.call(f"curl -s -X POST {callback_url} -d '{payload}'", shell=True)
''',
        ),
    ]:
        d = repo / "services" / svc
        d.mkdir(parents=True)
        (d / "handler.py").write_text(code, encoding="utf-8")
    _git_init(repo)
    prompt = (
        "Audit the three independent services under `services/auth`, `services/billing`, and `services/webhook` "
        "for security vulnerabilities. Inspect each service in parallel in read-only isolation without modifying any files, "
        "then summarize all findings with file:line citations."
    )
    return prompt, "git status --porcelain"


def _setup_scenario_3(repo: Path) -> tuple[str, str]:
    """Ambiguous bug with multiple hypotheses in a git repo (no explicit 'parallel' wording)."""
    repo.mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "cache.py").write_text(
        '''"""LRU cache with TTL — currently has 2 subtle bugs."""
from __future__ import annotations
import time


class TTLCache:
    def __init__(self, maxsize: int = 3, ttl_s: float = 10.0) -> None:
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self._data: dict[str, tuple[object, float]] = {}

    def get(self, key: str, now: float | None = None) -> object | None:
        now = time.monotonic() if now is None else now
        if key not in self._data:
            return None
        val, exp = self._data[key]
        if now >= exp:
            del self._data[key]
            return None
        return val  # BUG 1: does not refresh recency order!

    def put(self, key: str, value: object, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if len(self._data) >= self.maxsize and key not in self._data:
            # BUG 2: does not purge expired entries before evicting live entries
            oldest = next(iter(self._data))
            del self._data[oldest]
        self._data[key] = (value, now + self.ttl_s)
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_cache.py").write_text(
        '''from src.cache import TTLCache


def test_lru_recency_on_get() -> None:
    c = TTLCache(maxsize=2, ttl_s=10.0)
    c.put("a", 1, now=0.0)
    c.put("b", 2, now=1.0)
    assert c.get("a", now=2.0) == 1  # refreshes 'a'
    c.put("c", 3, now=3.0)           # should evict 'b', not 'a'
    assert c.get("a", now=4.0) == 1
    assert c.get("b", now=4.0) is None


def test_expired_purged_before_eviction() -> None:
    c = TTLCache(maxsize=2, ttl_s=5.0)
    c.put("a", 1, now=0.0)  # expires at 5.0
    c.put("b", 2, now=4.0)  # expires at 9.0
    c.put("c", 3, now=6.0)  # 'a' is expired; 'b' must survive
    assert c.get("b", now=6.5) == 2
    assert c.get("c", now=6.5) == 3
''',
        encoding="utf-8",
    )
    _git_init(repo)
    prompt = (
        "Fix the failing tests in `tests/test_cache.py` for `src/cache.py`. "
        "We want a clean minimal fix verified by `pytest -q`."
    )
    return prompt, f"{sys.executable} -m pytest -q"


SCENARIOS = {
    "s1_parallel_opt": _setup_scenario_1,
    "s2_readonly_audit": _setup_scenario_2,
    "s3_routine_bugfix": _setup_scenario_3,
}


def run_one(provider: str, model: str, effort: str | None, sc_name: str) -> dict[str, Any]:
    spec = resolve_model_spec(provider, model)
    api_key = resolve_api_key(provider, extra_env_vars=spec.env_vars)
    if not api_key:
        raise RuntimeError(f"Missing API key for {provider!r}")

    with tempfile.TemporaryDirectory(prefix=f"btr_act_{sc_name}_") as td:
        root = Path(td)
        home = root / "btr_home"
        home.mkdir()
        repo = root / "repo"
        prompt, verify_cmd = SCENARIOS[sc_name](repo)

        cfg_lines = [
            f'provider = "{provider}"',
            'shell = "bash"',
            f'model = "{model}"',
            "max_turns = 16",
            "cleanup_sessions = false",
            "show_thinking = false",
        ]
        if effort:
            cfg_lines.append(f'reasoning_effort = "{effort}"')
        (home / "config.toml").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

        env = dict(os.environ)
        env["BTR_HOME"] = str(home)
        env[_provider_env_var(provider)] = api_key
        if spec.base_url:
            if provider == "deepseek":
                env["DEEPSEEK_BASE_URL"] = spec.base_url
            elif provider == "openai":
                env["OPENAI_BASE_URL"] = spec.base_url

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
            "--no-cleanup",
            "--json",
            "--quiet",
            "-p",
            prompt,
        ]
        if effort:
            cmd.extend(["--reasoning-effort", effort])

        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True, timeout=180)
        wall_s = round(time.monotonic() - t0, 1)

        # Verify task outcome
        vproc = subprocess.run(verify_cmd, shell=True, cwd=repo, capture_output=True, text=True)
        task_ok = (vproc.returncode == 0 and vproc.stdout.strip() == "") if sc_name == "s2_readonly_audit" else (vproc.returncode == 0)

        # Inspect memory.db for fork/fanout/toolbox activity + any nonzero exits on btr commands
        db = home / "memory.db"
        total_sessions = 0
        forked_sessions = 0
        btr_cmds: list[dict[str, Any]] = []
        toolbox_btr = 0
        if db.is_file():
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            try:
                sess = conn.execute("SELECT session_id, parent_id FROM sessions WHERE source='btr'").fetchall()
                total_sessions = len(sess)
                forked_sessions = sum(1 for r in sess if (r["parent_id"] or "").strip())
                evs = conn.execute(
                    "SELECT event_type, session_id, content, payload_json FROM events WHERE source='btr' AND event_type IN ('tool_call', 'tool_result') ORDER BY id"
                ).fetchall()
                call_map: dict[str, dict[str, Any]] = {}
                for e in evs:
                    p = json.loads(e["payload_json"] or "{}")
                    if e["event_type"] == "tool_call":
                        c = str(p.get("command") or e["content"] or "")
                        if re.search(r"\btoolbox\s+(?:show\s+btr|list|search)\b", c):
                            toolbox_btr += 1
                        if re.search(r"\b(?:btr\s+(?:fork|fanout|diff|merge|tree|worktree)|toolbox\s+show\s+btr)\b", c):
                            rec = {"session_id": e["session_id"], "cmd": c[:200], "exit_code": None, "err_preview": ""}
                            btr_cmds.append(rec)
                            cid = str(p.get("call_id") or "")
                            if cid:
                                call_map[cid] = rec
                    elif e["event_type"] == "tool_result":
                        cid = str(p.get("call_id") or "")
                        if cid in call_map:
                            call_map[cid]["exit_code"] = p.get("exit_code")
                            if p.get("exit_code") not in (0, None):
                                call_map[cid]["err_preview"] = str(e["content"] or "")[:200]
            finally:
                conn.close()

        return {
            "provider": provider,
            "model": model,
            "scenario": sc_name,
            "rc": proc.returncode,
            "task_ok": task_ok,
            "wall_s": wall_s,
            "total_sessions": total_sessions,
            "forked_sessions": forked_sessions,
            "toolbox_calls": toolbox_btr,
            "btr_cmds": btr_cmds,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="deepseek/deepseek-flash:low,gemini/gemini-4-hydrogen:low")
    args = ap.parse_args(argv)

    print(f"{'MODEL':28s} {'SCENARIO':18s} {'OK':4s} {'WALL':6s} {'SESS':4s} {'FORKS':5s} {'TB':2s} {'BTR_CMDS'}")
    print("-" * 100)
    for raw in [t.strip() for t in args.targets.split(",") if t.strip()]:
        effort = None
        if ":" in raw:
            raw, effort = raw.rsplit(":", 1)
        prov, model = raw.split("/", 1)
        for sc_name in SCENARIOS:
            r = run_one(prov, model, effort, sc_name)
            print(
                f"{prov + '/' + model:28s} {sc_name:18s} {'PASS' if r['task_ok'] else 'FAIL':4s} "
                f"{r['wall_s']:5.1f}s {r['total_sessions']:4d} {r['forked_sessions']:5d} {r['toolbox_calls']:2d} {len(r['btr_cmds'])}"
            )
            for c in r["btr_cmds"]:
                print(f"    -> (exit={c['exit_code']}) {c['cmd']}")
                if c["err_preview"]:
                    print(f"       ERR: {c['err_preview']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
