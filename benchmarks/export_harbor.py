"""Export Harbor job directories into canonical `benchmarks/results/external/*.jsonl` telemetry logs."""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

_MEM_CMD_RE = re.compile(r"(?:^|[;&|(\s`])mem\s+(?:query|session|info|import|help|--help|-h)\b")
_CTX_CMD_RE = re.compile(r"(?:^|[;&|(\s`])ctx\s+(?:stats|show|prune|help|--help|-h)\b")


def _inspect_btr_memory_db(db_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "shell_exec_s": 0.0,
        "mem_invocations": 0,
        "ctx_invocations": 0,
        "shell_timeouts": 0,
        "shell_nonzero_exits": 0,
    }
    if not db_path.is_file():
        return out
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
        rows = conn.execute("SELECT event_type, payload_json FROM events WHERE source = 'btr'").fetchall()
        for ev_type, raw_p in rows:
            if ev_type != "tool_result":
                continue
            try:
                p = json.loads(raw_p or "{}")
            except ValueError:
                p = {}
            if not isinstance(p, dict):
                continue
            out["shell_exec_s"] += float(p.get("duration_s") or 0.0)
            cmd = str(p.get("command") or "")
            if _MEM_CMD_RE.search(cmd):
                out["mem_invocations"] += 1
            if _CTX_CMD_RE.search(cmd):
                out["ctx_invocations"] += 1
            if p.get("killed"):
                out["shell_timeouts"] += 1
            rc = p.get("exit_code")
            if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
                out["shell_nonzero_exits"] += 1
    except sqlite3.Error:
        pass
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
    out["shell_exec_s"] = round(float(out["shell_exec_s"]), 3)
    return out


def export_harbor_job(job_dir: Path, *, suite: str, out_jsonl: Path) -> list[dict[str, Any]]:
    """Parse every trial folder under *job_dir* and write canonical JSONL records to *out_jsonl*."""
    records: list[dict[str, Any]] = []
    job_name = job_dir.name
    for trial_dir in sorted(job_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        res_file = trial_dir / "result.json"
        if not res_file.is_file():
            continue
        res = json.loads(res_file.read_text(encoding="utf-8"))
        task_id = str(res.get("task_name") or trial_dir.name.split("__", 1)[0])
        agent_info = res.get("agent_info") or {}
        agent_res = res.get("agent_result") or {}
        meta = agent_res.get("metadata") if isinstance(agent_res.get("metadata"), dict) else {}
        verifier = res.get("verifier_result") or {}
        rewards = verifier.get("rewards") if isinstance(verifier.get("rewards"), dict) else {}
        raw_reward = rewards.get("reward", 0.0)
        reward = float(raw_reward) if isinstance(raw_reward, (int, float)) else 0.0
        passed = reward >= 1.0

        agent_name = str(agent_info.get("name") or "")
        harness = str(meta.get("harness") or ("btr" if "btr" in agent_name else "agy-native"))
        model = str(meta.get("model") or (agent_info.get("model_info") or {}).get("name") or "")
        in_tok = int(agent_res.get("n_input_tokens") or 0)
        cached_tok = int(agent_res.get("n_cache_tokens") or 0)
        out_tok = int(agent_res.get("n_output_tokens") or 0)
        think_tok = int(meta.get("thinking_tokens") or 0)
        uncached_in = max(0, in_tok - cached_tok)
        wall_s = float(meta.get("wall_s") or 0.0)

        shell_exec_s: float | None = None
        llm_wait_s: float | None = None
        mem_inv = 0
        ctx_inv = 0
        shell_to = 0
        shell_nz = 0
        last_ctx_tok = 0

        if harness == "btr":
            btr_sum_file = trial_dir / "agent" / "btr_summary.json"
            if btr_sum_file.is_file():
                with contextlib.suppress(ValueError, OSError):
                    bs = json.loads(btr_sum_file.read_text(encoding="utf-8"))
                    env_u = (bs.get("envelope") or {}).get("usage") or {}
                    last_ctx_tok = int(env_u.get("last_context_tokens") or 0)
            db_stats = _inspect_btr_memory_db(trial_dir / "agent" / "memory.db")
            shell_exec_s = db_stats["shell_exec_s"]
            llm_wait_s = round(max(0.0, wall_s - shell_exec_s), 3)
            mem_inv = db_stats["mem_invocations"]
            ctx_inv = db_stats["ctx_invocations"]
            shell_to = db_stats["shell_timeouts"]
            shell_nz = db_stats["shell_nonzero_exits"]

        records.append(
            {
                "suite": suite,
                "job_name": job_name,
                "trial_name": str(res.get("trial_name") or trial_dir.name),
                "task_id": task_id,
                "harness": harness,
                "agent": agent_name,
                "model": model,
                "passed": passed,
                "reward": reward,
                "status": str(meta.get("status") or ("done" if passed else "error")),
                "wall_s": round(wall_s, 3),
                "shell_exec_s": shell_exec_s,
                "llm_wait_s": llm_wait_s,
                "turns": int(meta.get("turns") or 0),
                "tool_calls": int(meta.get("tool_calls") or 0),
                "input_tokens": in_tok,
                "cached_tokens": cached_tok,
                "uncached_input_tokens": uncached_in,
                "cache_hit_rate": round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0,
                "output_tokens": out_tok,
                "thinking_tokens": think_tok,
                "last_context_tokens": last_ctx_tok,
                "transcript_edits": int(meta.get("transcript_edits") or 0),
                "mem_invocations": mem_inv,
                "ctx_invocations": ctx_inv,
                "shell_timeouts": shell_to,
                "shell_nonzero_exits": shell_nz,
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export a Harbor job directory to canonical btr external JSONL.")
    p.add_argument("job_dir", help="Path to benchmarks/.cache/jobs/<job_name>")
    p.add_argument("--suite", required=True, help="Suite label (e.g. terminal-bench@2.0, compilebench@1.0)")
    p.add_argument("--out", required=True, help="Output JSONL path")
    args = p.parse_args(argv)
    recs = export_harbor_job(Path(args.job_dir), suite=args.suite, out_jsonl=Path(args.out))
    print(f"Exported {len(recs)} trial(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
