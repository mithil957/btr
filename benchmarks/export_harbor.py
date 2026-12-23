"""Export Harbor job directories into canonical `benchmarks/results/external/*.jsonl` telemetry logs.

Supports `btr-http`, `btr-linux-agy`, `terminus-2`, `mini-swe-agent`, and `agy-native-linux`,
recovers real wall time and partial `memory.db` token usage on `AgentTimeoutError`, and computes
exact `cost_usd` from `btr.models` pricing tables.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from btr.models import estimate_cost_usd

_MEM_CMD_RE = re.compile(r"(?:^|[;&|(\s`])mem\s+(?:query|session|info|import|help|--help|-h)\b")
_CTX_CMD_RE = re.compile(r"(?:^|[;&|(\s`])ctx\s+(?:stats|show|prune|help|--help|-h)\b")


def _parse_iso_seconds(ts: Any) -> float | None:
    if not isinstance(ts, str) or not ts.strip():
        return None
    s = ts.strip().replace("Z", "+00:00")
    try:
        return _dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _wall_s_from_result_timestamps(res: dict[str, Any]) -> float:
    for section in ("agent_execution", "trial_execution"):
        sec = res.get(section)
        if isinstance(sec, dict):
            t0 = _parse_iso_seconds(sec.get("started_at"))
            t1 = _parse_iso_seconds(sec.get("finished_at"))
            if t0 is not None and t1 is not None and t1 >= t0:
                return round(t1 - t0, 3)
    t0 = _parse_iso_seconds(res.get("started_at"))
    t1 = _parse_iso_seconds(res.get("finished_at"))
    if t0 is not None and t1 is not None and t1 >= t0:
        return round(t1 - t0, 3)
    return 0.0


def _infer_provider_and_model(raw_model: str, *, explicit_provider: str = "") -> tuple[str, str]:
    m = raw_model.strip()
    if "/" in m:
        p, slug = m.split("/", 1)
        p_norm = p.strip().lower()
        slug = slug.strip()
        # Harbor litellm runs Meta/DeepSeek models under `openai/<slug>`; infer true vendor from slug!
        if p_norm in ("openai", "litellm", "custom"):
            low = slug.lower()
            if low.startswith("muse-"):
                return "meta", slug
            if low.startswith("deepseek"):
                return "deepseek", slug
            if low.startswith("mimo-"):
                return "mimo", slug
            if low.startswith("gemini"):
                return "gemini", slug
        if p_norm == "google":
            p_norm = "gemini"
        return p_norm, slug

    slug = m
    low = slug.lower()
    if explicit_provider and explicit_provider not in ("agy", "openai"):
        return ("gemini" if explicit_provider == "google" else explicit_provider), slug
    if low.startswith("gemini"):
        # Strip agy effort suffixes like gemini-4-hydrogen-low -> gemini-4-hydrogen for pricing lookup.
        base = re.sub(r"-(?:none|minimal|low|medium|high|xhigh|max)$", "", slug)
        return "gemini", base
    if low.startswith("muse-"):
        return "meta", slug
    if low.startswith("deepseek"):
        return "deepseek", slug
    if low.startswith("mimo-"):
        return "mimo", slug
    return explicit_provider or "openai", slug


def _inspect_btr_memory_db(db_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "shell_exec_s": 0.0,
        "mem_invocations": 0,
        "ctx_invocations": 0,
        "shell_timeouts": 0,
        "shell_nonzero_exits": 0,
        "partial_turns": 0,
        "partial_tool_calls": 0,
        "partial_input_tokens": 0,
        "partial_cached_tokens": 0,
        "partial_output_tokens": 0,
        "partial_thinking_tokens": 0,
        "partial_last_context_tokens": 0,
        "partial_transcript_edits": 0,
    }
    if not db_path.is_file():
        return out
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
        rows = conn.execute("SELECT event_type, payload_json FROM events WHERE source = 'btr' ORDER BY rowid ASC").fetchall()
        for ev_type, raw_p in rows:
            try:
                p = json.loads(raw_p or "{}")
            except ValueError:
                p = {}
            if not isinstance(p, dict):
                p = {}
            if ev_type == "assistant":
                out["partial_turns"] += 1
                itok = int(p.get("input_tokens") or 0)
                ctok = int(p.get("cached_tokens") or 0)
                otok = int(p.get("output_tokens") or 0)
                ttok = int(p.get("thinking_tokens") or 0)
                out["partial_input_tokens"] += itok
                out["partial_cached_tokens"] += ctok
                out["partial_output_tokens"] += otok
                out["partial_thinking_tokens"] += ttok
                if itok > 0:
                    out["partial_last_context_tokens"] = itok
            elif ev_type == "tool_call":
                out["partial_tool_calls"] += 1
            elif ev_type == "transcript_edit":
                out["partial_transcript_edits"] += 1
            elif ev_type == "tool_result":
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


def _inspect_atif_trajectory(agent_dir: Path) -> dict[str, Any]:
    """Extract turns, tool calls, and fallback tokens from Harbor ATIF (`trajectory.json`) or mini-swe-agent logs."""
    out = {
        "turns": 0,
        "tool_calls": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "last_context_tokens": 0,
    }
    traj = agent_dir / "trajectory.json"
    if not traj.is_file():
        return out
    try:
        data = json.loads(traj.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    if not isinstance(data, dict):
        return out
    steps = data.get("steps")
    if isinstance(steps, list):
        for st in steps:
            if not isinstance(st, dict):
                continue
            if st.get("source") == "agent":
                out["turns"] += 1
                tcs = st.get("tool_calls")
                if isinstance(tcs, list):
                    out["tool_calls"] += len(tcs)
                metrics = st.get("metrics")
                if isinstance(metrics, dict):
                    pt = int(metrics.get("prompt_tokens") or 0)
                    ct = int(metrics.get("cached_tokens") or 0)
                    ot = int(metrics.get("completion_tokens") or 0)
                    out["input_tokens"] += pt
                    out["cached_tokens"] += ct
                    out["output_tokens"] += ot
                    if pt > 0:
                        out["last_context_tokens"] = pt
    final_m = data.get("final_metrics")
    if isinstance(final_m, dict):
        if int(final_m.get("total_prompt_tokens") or 0) > 0:
            out["input_tokens"] = int(final_m["total_prompt_tokens"])
        if int(final_m.get("total_cached_tokens") or 0) > 0:
            out["cached_tokens"] = int(final_m["total_cached_tokens"])
        if int(final_m.get("total_completion_tokens") or 0) > 0:
            out["output_tokens"] = int(final_m["total_completion_tokens"])
    return out


def _normalize_harness_name(agent_name: str, meta_harness: str) -> str:
    if meta_harness:
        return meta_harness
    low = agent_name.lower()
    if "btr-http" in low:
        return "btr-http"
    if "btr" in low:
        return "btr-agy"
    if "terminus" in low:
        return "terminus-2"
    if "mini-swe" in low or "miniswe" in low:
        return "mini-swe-agent"
    if "agy" in low:
        return "agy-native"
    return agent_name or "unknown"


def export_harbor_job(
    job_dir: Path,
    *,
    suite: str,
    out_jsonl: Path,
    harness_override: str | None = None,
    model_override: str | None = None,
) -> list[dict[str, Any]]:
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
        exc_info = res.get("exception_info") if isinstance(res.get("exception_info"), dict) else {}
        exc_type = str(exc_info.get("exception_type") or "")
        verifier = res.get("verifier_result") or {}
        rewards = verifier.get("rewards") if isinstance(verifier.get("rewards"), dict) else {}
        raw_reward = rewards.get("reward", 0.0)
        reward = float(raw_reward) if isinstance(raw_reward, (int, float)) else 0.0
        passed = reward >= 1.0

        agent_name = str(agent_info.get("name") or "")
        harness = harness_override or _normalize_harness_name(agent_name, str(meta.get("harness") or ""))
        model_info = agent_info.get("model_info") if isinstance(agent_info.get("model_info"), dict) else {}
        raw_model = str(model_override or meta.get("model") or model_info.get("name") or "")
        in_tok = int(agent_res.get("n_input_tokens") or 0)
        cached_tok = int(agent_res.get("n_cache_tokens") or 0)
        out_tok = int(agent_res.get("n_output_tokens") or 0)
        think_tok = int(meta.get("thinking_tokens") or 0)
        turns = int(meta.get("turns") or 0)
        tool_calls = int(meta.get("tool_calls") or 0)
        transcript_edits = int(meta.get("transcript_edits") or 0)

        wall_s = float(meta.get("wall_s") or 0.0)
        if wall_s <= 0.0:
            wall_s = _wall_s_from_result_timestamps(res)

        shell_exec_s: float | None = None
        llm_wait_s: float | None = None
        mem_inv = 0
        ctx_inv = 0
        shell_to = 0
        shell_nz = 0
        last_ctx_tok = 0
        agent_dir = trial_dir / "agent"

        if harness.startswith("btr"):
            btr_sum_file = agent_dir / "btr_summary.json"
            if btr_sum_file.is_file():
                with contextlib.suppress(ValueError, OSError):
                    bs = json.loads(btr_sum_file.read_text(encoding="utf-8"))
                    env_u = (bs.get("envelope") or {}).get("usage") or {}
                    last_ctx_tok = int(env_u.get("last_context_tokens") or 0)
                    if wall_s <= 0.0 and isinstance(bs.get("metadata"), dict):
                        wall_s = float(bs["metadata"].get("wall_s") or 0.0)
            db_stats = _inspect_btr_memory_db(agent_dir / "memory.db")
            shell_exec_s = db_stats["shell_exec_s"]
            llm_wait_s = round(max(0.0, wall_s - shell_exec_s), 3)
            mem_inv = db_stats["mem_invocations"]
            ctx_inv = db_stats["ctx_invocations"]
            shell_to = db_stats["shell_timeouts"]
            shell_nz = db_stats["shell_nonzero_exits"]

            # Recover partial metrics from memory.db when AgentTimeoutError aborted before final JSON envelope!
            if in_tok == 0 and db_stats["partial_input_tokens"] > 0:
                in_tok = db_stats["partial_input_tokens"]
                cached_tok = db_stats["partial_cached_tokens"]
                out_tok = db_stats["partial_output_tokens"]
                think_tok = db_stats["partial_thinking_tokens"]
            if last_ctx_tok == 0 and db_stats["partial_last_context_tokens"] > 0:
                last_ctx_tok = db_stats["partial_last_context_tokens"]
            if turns == 0 and db_stats["partial_turns"] > 0:
                turns = db_stats["partial_turns"]
            if tool_calls == 0 and db_stats["partial_tool_calls"] > 0:
                tool_calls = db_stats["partial_tool_calls"]
            if transcript_edits == 0 and db_stats["partial_transcript_edits"] > 0:
                transcript_edits = db_stats["partial_transcript_edits"]
        else:
            atif = _inspect_atif_trajectory(agent_dir)
            if turns == 0 and atif["turns"] > 0:
                turns = atif["turns"]
            if tool_calls == 0 and atif["tool_calls"] > 0:
                tool_calls = atif["tool_calls"]
            if in_tok == 0 and atif["input_tokens"] > 0:
                in_tok = atif["input_tokens"]
                cached_tok = atif["cached_tokens"]
                out_tok = atif["output_tokens"]
            if last_ctx_tok == 0 and atif["last_context_tokens"] > 0:
                last_ctx_tok = atif["last_context_tokens"]

        uncached_in = max(0, in_tok - cached_tok)
        prov_for_price, model_for_price = _infer_provider_and_model(
            raw_model,
            explicit_provider=str(meta.get("provider") or ""),
        )
        cost_usd = round(
            estimate_cost_usd(
                prov_for_price,
                model_for_price,
                input_tokens=in_tok,
                cached_tokens=cached_tok,
                output_tokens=out_tok,
            ),
            6,
        )

        status = str(meta.get("status") or "")
        if not status:
            if "Timeout" in exc_type:
                status = "timeout"
            elif exc_type:
                status = f"error:{exc_type}"
            else:
                status = "done" if passed else "completed"

        records.append(
            {
                "suite": suite,
                "job_name": job_name,
                "trial_name": str(res.get("trial_name") or trial_dir.name),
                "task_id": task_id,
                "harness": harness,
                "agent": agent_name,
                "provider": prov_for_price,
                "model": raw_model,
                "passed": passed,
                "reward": reward,
                "status": status,
                "exception_type": exc_type,
                "wall_s": round(wall_s, 3),
                "shell_exec_s": shell_exec_s,
                "llm_wait_s": llm_wait_s,
                "turns": turns,
                "tool_calls": tool_calls,
                "input_tokens": in_tok,
                "cached_tokens": cached_tok,
                "uncached_input_tokens": uncached_in,
                "cache_hit_rate": round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0,
                "output_tokens": out_tok,
                "thinking_tokens": think_tok,
                "last_context_tokens": last_ctx_tok,
                "cost_usd": cost_usd,
                "transcript_edits": transcript_edits,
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
    p.add_argument("--suite", required=True, help="Suite label (e.g. terminal-bench@2.0, tb-pro)")
    p.add_argument("--out", required=True, help="Output JSONL path")
    p.add_argument("--harness", default=None, help="Optional harness label override")
    p.add_argument("--model", default=None, help="Optional model label override")
    args = p.parse_args(argv)
    recs = export_harbor_job(
        Path(args.job_dir),
        suite=args.suite,
        out_jsonl=Path(args.out),
        harness_override=args.harness,
        model_override=args.model,
    )
    print(f"Exported {len(recs)} trial(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
