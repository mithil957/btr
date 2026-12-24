"""Inspect organic fork/merge activation and live provider KV-cache hit rates from Harbor job memory.db files."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

_BRANCH_CMD_RE = re.compile(
    r"\b(?:btr\s+(?:fork|fanout|diff|merge|tree|worktree)|mem\s+tree|toolbox\s+(?:show\s+btr|search\s+fork|list))\b"
)


def inspect_trial(trial_dir: Path) -> dict[str, Any]:
    task_id = trial_dir.name.split("__", 1)[0]
    cfg_path = trial_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            t_path = ((cfg.get("task") or {}).get("path") or "").rstrip("/")
            if t_path:
                task_id = Path(t_path).name
        except Exception:
            pass
    res_path = trial_dir / "result.json"
    passed = False
    completed = res_path.is_file()
    reward = None
    exception_type = None
    if completed:
        res = json.loads(res_path.read_text(encoding="utf-8"))
        vr = res.get("verifier_result") or {}
        rewards = vr.get("rewards") or {}
        if rewards:
            val = next(iter(rewards.values()))
            reward = float(val) if isinstance(val, (int, float)) else None
            passed = bool(reward is not None and reward >= 1.0)
        exc = res.get("exception_info")
        if isinstance(exc, dict):
            exception_type = exc.get("exception_type")

    db_path = trial_dir / "agent" / "memory.db"
    summary_path = trial_dir / "agent" / "btr_summary.json"
    wall_s = None
    if summary_path.is_file():
        summ = json.loads(summary_path.read_text(encoding="utf-8"))
        meta = summ.get("metadata") if isinstance(summ.get("metadata"), dict) else {}
        wall_s = meta.get("wall_s") if meta.get("wall_s") is not None else summ.get("wall_s")

    out: dict[str, Any] = {
        "task_id": task_id,
        "trial_name": trial_dir.name,
        "completed": completed,
        "passed": passed,
        "reward": reward,
        "exception_type": exception_type,
        "wall_s": round(float(wall_s), 1) if isinstance(wall_s, (int, float)) else None,
        "total_sessions": 0,
        "forked_sessions": 0,
        "toolbox_btr_calls": 0,
        "fork_cmd_calls": 0,
        "fanout_cmd_calls": 0,
        "merge_cmd_calls": 0,
        "ctx_calls": 0,
        "branch_commands": [],
        "child_turn1_cache": [],
        "parent_tokens": {"in": 0, "cached": 0, "out": 0, "turns": 0},
        "children_tokens": {"in": 0, "cached": 0, "out": 0, "turns": 0},
    }
    if not db_path.is_file():
        return out

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        sess_rows = conn.execute(
            "SELECT session_id, parent_id, title, model, meta_json FROM sessions WHERE source = 'btr' ORDER BY started_at"
        ).fetchall()
        out["total_sessions"] = len(sess_rows)
        child_ids = {r["session_id"] for r in sess_rows if (r["parent_id"] or "").strip()}
        out["forked_sessions"] = len(child_ids)

        # Inspect tool_call events for fork/fanout/merge/toolbox/ctx usage.
        tc_rows = conn.execute(
            "SELECT session_id, seq, content, payload_json FROM events WHERE source = 'btr' AND event_type = 'tool_call' ORDER BY id"
        ).fetchall()
        for r in tc_rows:
            payload = json.loads(r["payload_json"] or "{}")
            cmd = str(payload.get("command") or r["content"] or "")
            if re.search(r"\bctx\s+(?:stats|show|prune)\b", cmd):
                out["ctx_calls"] += 1
            if _BRANCH_CMD_RE.search(cmd):
                out["branch_commands"].append({"session_id": r["session_id"], "command": cmd[:220]})
                if re.search(r"\btoolbox\s+(?:show\s+btr|search\s+fork)\b", cmd):
                    out["toolbox_btr_calls"] += 1
                if re.search(r"\bbtr\s+fork\b", cmd):
                    out["fork_cmd_calls"] += 1
                if re.search(r"\bbtr\s+fanout\b", cmd):
                    out["fanout_cmd_calls"] += 1
                if re.search(r"\bbtr\s+merge\b", cmd):
                    out["merge_cmd_calls"] += 1

        # Inspect turn_end / usage events per session to measure live provider KV-cache hits!
        te_rows = conn.execute(
            "SELECT session_id, seq, payload_json FROM events WHERE source = 'btr' AND event_type = 'assistant' ORDER BY id"
        ).fetchall()
        seen_child_t1: set[str] = set()
        for r in te_rows:
            sid = str(r["session_id"])
            p = json.loads(r["payload_json"] or "{}")
            usage = p.get("usage") if isinstance(p.get("usage"), dict) else p
            in_tok = int(usage.get("input_tokens") or 0)
            c_tok = int(usage.get("cached_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            bucket = out["children_tokens"] if sid in child_ids else out["parent_tokens"]
            bucket["in"] += in_tok
            bucket["cached"] += c_tok
            bucket["out"] += out_tok
            bucket["turns"] += 1
            if sid in child_ids and sid not in seen_child_t1:
                seen_child_t1.add(sid)
                pct = round(100.0 * c_tok / max(1, in_tok), 1)
                out["child_turn1_cache"].append(
                    {"session_id": sid, "input_tokens": in_tok, "cached_tokens": c_tok, "cache_pct": pct}
                )
    finally:
        conn.close()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect Harbor job memory.db files for fork/merge telemetry.")
    ap.add_argument("job_dir", type=Path)
    ap.add_argument("--baseline", type=Path, default=None, help="Optional baseline JSONL to compare pass/fail")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    base_map: dict[str, dict[str, Any]] = {}
    if args.baseline and args.baseline.is_file():
        for line in args.baseline.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                base_map[str(row.get("task_id"))] = row

    trials = sorted(p for p in args.job_dir.iterdir() if p.is_dir() and "__" in p.name)
    rows = [inspect_trial(t) for t in trials]
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    print(
        f"{'TASK':44s} {'BASE':4s} {'NEW':4s} {'WALL':6s} {'SESS':4s} {'FORK':4s} {'FAN':3s} {'TB':2s} {'CTX':3s} {'CHILD_T1_CACHE'}"
    )
    print("-" * 110)
    passed_new = 0
    passed_base = 0
    activated = 0
    for r in rows:
        b = base_map.get(r["task_id"])
        b_lbl = ("PASS" if b.get("passed") else "FAIL") if b else "—"
        if b and b.get("passed"):
            passed_base += 1
        n_lbl = "RUN " if not r["completed"] else ("PASS" if r["passed"] else ("EXC" if r["exception_type"] else "FAIL"))
        if r["passed"]:
            passed_new += 1
        if r["forked_sessions"] > 0 or r["fork_cmd_calls"] > 0 or r["fanout_cmd_calls"] > 0:
            activated += 1
        wall_str = f"{r['wall_s']:5.1f}s" if r["wall_s"] is not None else "  —  "
        cache_str = (
            ", ".join(f"{c['cache_pct']:.0f}%({c['cached_tokens']}/{c['input_tokens']})" for c in r["child_turn1_cache"])
            if r["child_turn1_cache"]
            else "—"
        )
        print(
            f"{r['task_id']:44s} {b_lbl:4s} {n_lbl:4s} {wall_str} {r['total_sessions']:4d} "
            f"{r['fork_cmd_calls']:4d} {r['fanout_cmd_calls']:3d} {r['toolbox_btr_calls']:2d} {r['ctx_calls']:3d} {cache_str}"
        )
        for cmd in r["branch_commands"]:
            print(f"    -> [{cmd['session_id'][:12]}] {cmd['command']}")
    print("-" * 110)
    print(
        f"Summary: {passed_new}/{len(rows)} passed (baseline {passed_base}/{len(rows)}) | "
        f"fork/fanout activated on {activated}/{len(rows)} tasks"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
