"""LongMemEval-S head-to-head benchmark runner: `btr` (SQLite FTS5 `mem`) vs native `agy` (session files).

Seeds the exact same ~45-53 multi-session (~115k tokens) LongMemEval-S history per question into:
  - `btr`: isolated `memory.db` (`MemoryStore`) queried via `mem` (`describe`, `search`, `query`)
  - `agy`: isolated workspace `./history/index.tsv` + `./history/<session_id>.txt`

Usage:
    uv run python -m benchmarks.longmemeval_runner --model gemini-4-neon-medium --per-category 2
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as _dt
import json
import re
import shutil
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
from btr.memory import MemoryStore
from btr.providers.agy import extract_usage_from_steps
from btr.registry import create_provider, create_shell
from btr.session import SessionStore
from btr.toolbox import ensure_builtin_shims
from btr.types import EventType

from .runner import prepare_isolated_agy_home

DEFAULT_DATASET = Path(__file__).resolve().parent / ".cache" / "datasets" / "longmemeval" / "longmemeval_s_cleaned.json"
DEFAULT_OUT = Path(__file__).resolve().parent / ".cache" / "jobs" / "longmemeval_results.jsonl"
_DATE_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})\s+\([^)]+\)\s+(\d{2}):(\d{2})$")
_MEM_CMD_RE = re.compile(r"(?:^|[;&|(\s`])mem(?:\s|$)")


def _parse_lme_date(raw: str) -> str:
    m = _DATE_RE.match(raw.strip())
    if not m:
        return "2023-01-01T00:00:00.000Z"
    y, mo, d, hh, mm = (int(x) for x in m.groups())
    return _dt.datetime(y, mo, d, hh, mm, tzinfo=_dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def select_balanced_questions(dataset: list[dict[str, Any]], *, per_category: int = 2) -> list[dict[str, Any]]:
    """Deterministically pick *per_category* questions from each of the 5 LongMemEval competencies."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "single-session-user": [],
        "multi-session": [],
        "temporal-reasoning": [],
        "knowledge-update": [],
        "abstention": [],
    }
    for item in dataset:
        qid = str(item.get("question_id") or "")
        qtype = str(item.get("question_type") or "")
        if qid.endswith("_abs"):
            if len(buckets["abstention"]) < per_category:
                buckets["abstention"].append({**item, "_eval_category": "abstention"})
        elif qtype in buckets and len(buckets[qtype]) < per_category:
            buckets[qtype].append({**item, "_eval_category": qtype})
        if all(len(v) >= per_category for v in buckets.values()):
            break
    out: list[dict[str, Any]] = []
    for cat in ("single-session-user", "multi-session", "temporal-reasoning", "knowledge-update", "abstention"):
        out.extend(buckets[cat])
    return out


def _seed_btr_memory(db_path: Path, item: dict[str, Any]) -> int:
    """Populate *db_path* with all historical haystack sessions and exact timestamps."""
    total_events = 0
    sessions = item["haystack_sessions"]
    sids = item["haystack_session_ids"]
    dates = item["haystack_dates"]
    with MemoryStore(db_path) as store:
        for sid, raw_date, turns in zip(sids, dates, sessions, strict=True):
            iso_ts = _parse_lme_date(raw_date)
            first_user = ""
            for t in turns:
                if t.get("role") == "user" and t.get("content"):
                    first_user = str(t["content"]).splitlines()[0][:100]
                    break
            store.upsert_session(
                str(sid),
                source="history",
                title=first_user or f"session {sid}",
                started_at=iso_ts,
                updated_at=iso_ts,
                meta={"date_label": raw_date},
            )
            for seq, t in enumerate(turns):
                role = str(t.get("role") or "user")
                ev_type = EventType.USER if role == "user" else EventType.ASSISTANT
                store.append_event(
                    str(sid),
                    source="history",
                    event_type=ev_type,
                    role=role,
                    content=str(t.get("content") or ""),
                    ts=iso_ts,
                    seq=seq,
                )
                total_events += 1
    return total_events


def _seed_agy_history_dir(work_dir: Path, item: dict[str, Any]) -> int:
    """Write the exact same haystack sessions as clean text files under `./history/`."""
    hist_dir = work_dir / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    sessions = item["haystack_sessions"]
    sids = item["haystack_session_ids"]
    dates = item["haystack_dates"]
    index_lines = ["session_id\tdate\tiso_ts\tfile"]
    total_events = 0
    for idx, (sid, raw_date, turns) in enumerate(zip(sids, dates, sessions, strict=True), 1):
        iso_ts = _parse_lme_date(raw_date)
        safe_sid = re.sub(r"[^A-Za-z0-9._-]", "_", str(sid))
        fname = f"{idx:03d}_{safe_sid}.txt"
        index_lines.append(f"{sid}\t{raw_date}\t{iso_ts}\thistory/{fname}")
        lines = [f"SESSION_ID: {sid}", f"DATE: {raw_date} ({iso_ts})", ""]
        for seq, t in enumerate(turns):
            role = str(t.get("role") or "user").upper()
            lines.append(f"[{seq}] {role}: {t.get('content', '')}")
            lines.append("")
            total_events += 1
        (hist_dir / fname).write_text("\n".join(lines), encoding="utf-8")
    (hist_dir / "index.tsv").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return total_events


@dataclass(slots=True)
class LmeTrialRecord:
    question_id: str
    category: str
    harness: str
    model: str
    question: str
    question_date: str
    gold_answer: str
    prediction: str
    status: str
    wall_s: float
    turns: int
    tool_calls: int
    mem_calls: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    thinking_tokens: int
    haystack_sessions: int
    haystack_events: int
    error: str = ""


async def _run_btr_question(item: dict[str, Any], *, model: str, timeout_s: int = 180) -> LmeTrialRecord:
    with tempfile.TemporaryDirectory(prefix="lme_btr_") as td:
        root = Path(td)
        work_dir = root / "work"
        work_dir.mkdir()
        home_dir = ensure_home(root / "home")
        ensure_builtin_shims(home_dir)
        n_events = _seed_btr_memory(home_dir / "memory.db", item)

        prompt = (
            f"Today's date is {item['question_date']}.\n"
            "Answer the user's question accurately and concisely using the past conversation history "
            "stored in SQLite memory (accessible via `mem describe`, `mem search`, and `mem query`; "
            "past sessions have source='history' and exact UTC timestamps in `sessions.started_at` / `events.ts`).\n"
            "If the information is genuinely not mentioned anywhere in past conversations, clearly state "
            "that it was not mentioned / you do not have that information.\n\n"
            f"Question: {item['question']}"
        )

        cfg = Config(
            workdir=str(work_dir),
            model=model,
            max_turns=15,
            provider_timeout_s=timeout_s,
            shell_timeout_s=30,
            cleanup_sessions=True,
        )
        shell = create_shell("bash", validate=True)
        provider = create_provider("agy", home=home_dir, config=cfg, shell_name=shell.shell_name)
        store = SessionStore(home_dir)

        t0 = time.monotonic()
        mem_calls = 0
        pred = ""
        status = "error"
        err = ""
        turns = tool_calls = in_tok = cac_tok = out_tok = th_tok = 0
        try:
            with store.create(cfg, provider=provider.name, shell=shell.shell_name) as sess:
                engine = TurnEngine(session=sess, provider=provider, shell=shell)
                try:
                    async with asyncio.timeout(timeout_s):
                        async for ev in engine.run_turn(prompt):
                            if isinstance(ev, ToolEndEvent):
                                if _MEM_CMD_RE.search(ev.call.command):
                                    mem_calls += 1
                            elif isinstance(ev, RunFinishedEvent):
                                status = ev.status
                                pred = ev.response
                except TimeoutError:
                    engine.cancel()
                    status = "timeout"
                    err = f"exceeded {timeout_s}s"
                except Exception as exc:
                    err = str(exc)[:300]
                m = sess.meta
                turns, tool_calls = m.turn, m.tool_calls
                in_tok, cac_tok, out_tok, th_tok = m.input_tokens, m.cached_tokens, m.output_tokens, m.thinking_tokens
        finally:
            await provider.cleanup()

        return LmeTrialRecord(
            question_id=str(item["question_id"]),
            category=str(item["_eval_category"]),
            harness="btr-mem",
            model=model,
            question=str(item["question"]),
            question_date=str(item["question_date"]),
            gold_answer=str(item["answer"]),
            prediction=pred.strip(),
            status=status,
            wall_s=round(time.monotonic() - t0, 2),
            turns=turns,
            tool_calls=tool_calls,
            mem_calls=mem_calls,
            input_tokens=in_tok,
            cached_tokens=cac_tok,
            output_tokens=out_tok,
            thinking_tokens=th_tok,
            haystack_sessions=len(item["haystack_sessions"]),
            haystack_events=n_events,
            error=err,
        )


def _load_agy_steps(conv_id: str, *, agy_cli_home: Path | None = None) -> list[dict[str, Any]]:
    if not conv_id:
        return []
    cli_home = agy_cli_home if agy_cli_home is not None else (Path.home() / ".gemini" / "antigravity-cli")
    logs = cli_home / "brain" / conv_id / ".system_generated" / "logs"
    for fname in ("transcript_full.jsonl", "transcript.jsonl"):
        p = logs / fname
        if not p.is_file():
            continue
        steps: list[dict[str, Any]] = []
        for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            with contextlib.suppress(ValueError):
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    steps.append(obj)
        return steps
    return []


def _run_agy_question(item: dict[str, Any], *, model: str, timeout_s: int = 180) -> LmeTrialRecord:
    with tempfile.TemporaryDirectory(prefix="lme_agy_") as td:
        root = Path(td)
        work_dir = root / "work"
        work_dir.mkdir()
        isolated_home = root / "agy_isolated_home"
        env = prepare_isolated_agy_home(isolated_home)
        agy_cli_home = Path(env["ANTIGRAVITY_CLI_HOME"])
        n_events = _seed_agy_history_dir(work_dir, item)

        prompt = (
            f"Today's date is {item['question_date']}.\n"
            "Answer the user's question accurately and concisely using the past conversation history "
            "stored in `./history/` (`./history/index.tsv` lists every session_id, date, and file path; "
            "full session transcripts are in `./history/*.txt`).\n"
            "If the information is genuinely not mentioned anywhere in past conversations, clearly state "
            "that it was not mentioned / you do not have that information.\n\n"
            f"Question: {item['question']}"
        )

        agy_bin = shutil.which("agy") or "agy"
        cmd = [
            agy_bin,
            "-p",
            prompt,
            "--no-server",
            "--model",
            model,
            "--output-format",
            "json",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--print-timeout",
            f"{timeout_s}s",
        ]
        t0 = time.monotonic()
        status = "error"
        err = ""
        pred = ""
        raw_json: dict[str, Any] = {}
        conv_id = ""
        try:
            proc = subprocess.run(cmd, cwd=work_dir, env=env, capture_output=True, text=True, timeout=timeout_s + 15)
            out = proc.stdout.strip()
            if out:
                for ln in reversed(out.splitlines()):
                    with contextlib.suppress(ValueError):
                        obj = json.loads(ln)
                        if isinstance(obj, dict):
                            raw_json = obj
                            break
                if not raw_json:
                    with contextlib.suppress(ValueError):
                        obj = json.loads(out)
                        if isinstance(obj, dict):
                            raw_json = obj
            conv_id = str(raw_json.get("conversation_id") or "")
            pred = str(raw_json.get("response") or "").strip()
            status = "done" if proc.returncode == 0 else "error"
            if proc.returncode != 0:
                err = (proc.stderr or out)[:300]
        except subprocess.TimeoutExpired:
            status = "timeout"
            err = f"exceeded {timeout_s}s"
        wall_s = round(time.monotonic() - t0, 2)

        steps = _load_agy_steps(conv_id, agy_cli_home=agy_cli_home)
        usage, _, _ = extract_usage_from_steps(steps)
        if usage.input_tokens == 0 and isinstance(raw_json.get("usage"), dict):
            u = raw_json["usage"]
            unc = int(u.get("input_tokens") or 0)
            cac = int(u.get("cache_read_tokens") or u.get("cache_read_input_tokens") or 0)
            in_tok, cac_tok = unc + cac, cac
            out_tok = int(u.get("output_tokens") or 0)
            th_tok = int(u.get("thinking_tokens") or 0)
        else:
            in_tok, cac_tok, out_tok, th_tok = (
                usage.input_tokens,
                usage.cached_tokens,
                usage.output_tokens,
                usage.thinking_tokens,
            )

        turns = sum(1 for s in steps if s.get("type") == "PLANNER_RESPONSE") or int(raw_json.get("num_turns") or 1)
        tool_calls = sum(
            len(s["tool_calls"])
            for s in steps
            if s.get("type") == "PLANNER_RESPONSE" and isinstance(s.get("tool_calls"), list)
        )

        if conv_id:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run([agy_bin, "conversations", "delete", conv_id], env=env, capture_output=True, timeout=15)

        return LmeTrialRecord(
            question_id=str(item["question_id"]),
            category=str(item["_eval_category"]),
            harness="agy-files",
            model=model,
            question=str(item["question"]),
            question_date=str(item["question_date"]),
            gold_answer=str(item["answer"]),
            prediction=pred,
            status=status,
            wall_s=wall_s,
            turns=turns,
            tool_calls=tool_calls,
            mem_calls=0,
            input_tokens=in_tok,
            cached_tokens=cac_tok,
            output_tokens=out_tok,
            thinking_tokens=th_tok,
            haystack_sessions=len(item["haystack_sessions"]),
            haystack_events=n_events,
            error=err,
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run LongMemEval-S head-to-head: btr (mem) vs native agy (files).")
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--model", default="gemini-4-neon-medium")
    p.add_argument("--per-category", type=int, default=2)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args(argv)

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    selected = select_balanced_questions(dataset, per_category=args.per_category)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    print(f"Running {len(selected)} LongMemEval-S questions ({args.per_category}/category) on {args.model}...", file=sys.stderr)
    for idx, item in enumerate(selected, 1):
        qid = item["question_id"]
        cat = item["_eval_category"]
        print(f"[{idx}/{len(selected)}] {cat} | {qid} ({len(item['haystack_sessions'])} sessions)", file=sys.stderr, flush=True)

        btr_rec = asyncio.run(_run_btr_question(item, model=args.model))
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(btr_rec), ensure_ascii=False) + "\n")
        print(
            f"  btr-mem  : {btr_rec.wall_s:5.1f}s turns={btr_rec.turns} tools={btr_rec.tool_calls} mem={btr_rec.mem_calls} "
            f"in={btr_rec.input_tokens:,} | pred={btr_rec.prediction[:90]!r}",
            file=sys.stderr,
            flush=True,
        )

        agy_rec = _run_agy_question(item, model=args.model)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(agy_rec), ensure_ascii=False) + "\n")
        print(
            f"  agy-files: {agy_rec.wall_s:5.1f}s turns={agy_rec.turns} tools={agy_rec.tool_calls} "
            f"in={agy_rec.input_tokens:,} | pred={agy_rec.prediction[:90]!r}",
            file=sys.stderr,
            flush=True,
        )
    print(f"Saved results to {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
