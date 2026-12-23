"""Leak-free LongMemEval-S v2 3-arm benchmark runner with automated grading and exact USD cost accounting.

Fixes all methodological flaws identified in v0.3:
  1. Deterministically anonymizes EVERY haystack session ID to `sess_001`..`sess_NNN` (sorted by date)
     so ground-truth `answer_*` / `*_abs` markers NEVER appear in SQLite or flat files.
  2. Runs 3 controlled arms on the exact same direct HTTP model:
       - `btr-mem`:       btr harness + SQLite FTS5 `memory.db` (`mem` CLI)
       - `baseline-mem`:  plain ReAct bash harness + exact same pre-indexed SQLite FTS5 `memory.db` (`sqlite3`)
       - `baseline-files`: plain ReAct bash harness + flat `./history/sess_NNN.txt` + `index.tsv`
  3. Includes an in-repo reproducible automated grader (exact match + temperature-0 LLM judge over HTTP).

Usage:
    uv run python -m benchmarks.longmemeval_runner --provider deepseek --model deepseek-flash --per-category 10 --concurrency 4
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as _dt
import json
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from btr.auth import resolve_api_key
from btr.config import Config, ensure_home
from btr.engine import TurnEngine
from btr.events import RunFinishedEvent, ToolEndEvent
from btr.memory import MemoryStore
from btr.models import estimate_cost_usd, resolve_model_spec
from btr.providers.gemini import GeminiHttpProvider
from btr.providers.openai_compat import OpenAICompatibleHttpProvider
from btr.registry import create_provider, create_shell
from btr.session import SessionStore
from btr.toolbox import ensure_builtin_shims
from btr.types import EventType, ProviderKind, ReasoningEffort

DEFAULT_DATASET = Path(__file__).resolve().parent / ".cache" / "datasets" / "longmemeval" / "longmemeval_s_cleaned.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "external" / "longmemeval_s_v04.jsonl"
_DATE_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})\s+\([^)]+\)\s+(\d{2}):(\d{2})$")
_MEM_CMD_RE = re.compile(r"(?:^|[;&|(\s`])mem(?:\s|$)")
_SQLITE_CMD_RE = re.compile(r"(?:^|[;&|(\s`])(?:sqlite3|python3?)\b")

_BASELINE_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to a single `shell` tool executing `bash -c` commands "
    "in the current working directory. Use the shell tool to inspect the provided conversation history "
    "and answer the user's question accurately and concisely. Do not guess facts that are not in the history."
)


def _parse_lme_date(raw: str) -> str:
    m = _DATE_RE.match(raw.strip())
    if not m:
        return "2023-01-01T00:00:00.000Z"
    y, mo, d, hh, mm = (int(x) for x in m.groups())
    return _dt.datetime(y, mo, d, hh, mm, tzinfo=_dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def anonymize_haystack(item: dict[str, Any]) -> list[tuple[str, str, str, list[dict[str, Any]]]]:
    """Return chronologically sorted `(anon_sid, raw_date, iso_ts, turns)` with zero `answer_*`/`*_abs` leakage."""
    rows: list[tuple[str, int, str, list[dict[str, Any]]]] = []
    sessions = item["haystack_sessions"]
    dates = item["haystack_dates"]
    for orig_idx, (raw_date, turns) in enumerate(zip(dates, sessions, strict=True)):
        iso_ts = _parse_lme_date(str(raw_date))
        rows.append((iso_ts, orig_idx, str(raw_date), list(turns)))
    # Chronological order gives clean realistic IDs (`sess_001`..`sess_NNN`) with zero leak of ground-truth IDs.
    rows.sort(key=lambda r: (r[0], r[1]))
    out: list[tuple[str, str, str, list[dict[str, Any]]]] = []
    for idx, (iso_ts, _orig_idx, raw_date, turns) in enumerate(rows, 1):
        out.append((f"sess_{idx:03d}", raw_date, iso_ts, turns))
    return out


def select_balanced_questions(dataset: list[dict[str, Any]], *, per_category: int = 10) -> list[dict[str, Any]]:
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


def seed_anonymized_memory_db(db_path: Path, item: dict[str, Any]) -> int:
    """Populate *db_path* with anonymized `sess_001`..`sess_NNN` sessions and exact UTC timestamps."""
    total_events = 0
    anon_sessions = anonymize_haystack(item)
    with MemoryStore(db_path) as store:
        for sid, raw_date, iso_ts, turns in anon_sessions:
            first_user = ""
            for t in turns:
                if t.get("role") == "user" and t.get("content"):
                    first_user = str(t["content"]).splitlines()[0][:100]
                    break
            store.upsert_session(
                sid,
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
                    sid,
                    source="history",
                    event_type=ev_type,
                    role=role,
                    content=str(t.get("content") or ""),
                    ts=iso_ts,
                    seq=seq,
                )
                total_events += 1
    return total_events


def seed_anonymized_history_files(work_dir: Path, item: dict[str, Any]) -> int:
    """Write the exact same anonymized `sess_001.txt`..`sess_NNN.txt` files + `index.tsv` under `./history/`."""
    hist_dir = work_dir / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    anon_sessions = anonymize_haystack(item)
    index_lines = ["session_id\tdate\tiso_ts\tfile"]
    total_events = 0
    for sid, raw_date, iso_ts, turns in anon_sessions:
        fname = f"{sid}.txt"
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
    provider: str
    model: str
    question: str
    question_date: str
    gold_answer: str
    prediction: str
    passed: bool
    grade_reason: str
    status: str
    wall_s: float
    turns: int
    tool_calls: int
    mem_calls: int
    input_tokens: int
    cached_tokens: int
    uncached_input_tokens: int
    output_tokens: int
    thinking_tokens: int
    cost_usd: float
    haystack_sessions: int
    haystack_events: int
    error: str = ""


def _make_http_provider(
    provider: str,
    model: str,
    *,
    home: Path,
    reasoning_effort: str | None,
    shell_name: str,
    timeout_s: int,
    prompt_text: str | None = None,
) -> Any:
    norm = "gemini" if provider == "google" else provider
    if norm == "gemini":
        return GeminiHttpProvider(
            model=model,
            reasoning_effort=reasoning_effort,
            home=home,
            shell_name=shell_name,
            prompt_text=prompt_text,
            timeout_s=timeout_s,
        )
    if norm in ("meta", "deepseek", "mimo", "openai"):
        return OpenAICompatibleHttpProvider(
            provider_name=norm,
            model=model,
            reasoning_effort=reasoning_effort,
            home=home,
            shell_name=shell_name,
            prompt_text=prompt_text,
            timeout_s=timeout_s,
        )
    cfg = Config(
        provider=ProviderKind(norm),
        model=model,
        reasoning_effort=ReasoningEffort(reasoning_effort) if reasoning_effort else None,
        provider_timeout_s=timeout_s,
    )
    return create_provider(norm, home=home, config=cfg, shell_name=shell_name)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


async def grade_lme_answer(
    *,
    question: str,
    category: str,
    gold_answer: str,
    prediction: str,
    judge_provider: str = "deepseek",
    judge_model: str = "deepseek-flash",
) -> tuple[bool, str]:
    """Reproducible automated LongMemEval grader (exact shortcut + temperature-0 HTTP LLM judge)."""
    pred = prediction.strip()
    gold = gold_answer.strip()
    if not pred:
        return False, "empty_prediction"

    if category != "abstention":
        n_pred = _norm_text(pred)
        n_gold = _norm_text(gold)
        if n_gold and len(n_gold) >= 3 and (n_gold == n_pred or (len(n_gold) >= 8 and n_gold in n_pred)):
            return True, "exact_substring_match"

    api_key = resolve_api_key(judge_provider)
    spec = resolve_model_spec(judge_provider, judge_model)
    if not api_key or not spec.base_url:
        # Offline deterministic fallback when judge credentials are absent.
        if category == "abstention":
            abst_hits = ("not mentioned", "no information", "do not have", "don't have", "never mentioned", "cannot find", "couldn't find", "no record")
            ok = any(k in pred.lower() for k in abst_hits)
            return ok, "heuristic_abstention_fallback"
        ok = _norm_text(gold) in _norm_text(pred) if _norm_text(gold) else False
        return ok, "heuristic_substring_fallback"

    import httpx

    if category == "abstention":
        rubric = (
            "This is an ABSTENTION question whose answer was NOT present in the user's past conversations. "
            "Mark `correct: true` ONLY IF the model clearly states that the information is not mentioned, "
            "unknown, or not found in the conversation history (without fabricating a specific answer). "
            "Mark `correct: false` if the model guesses or fabricates an answer."
        )
    elif category == "knowledge-update":
        rubric = (
            "This is a KNOWLEDGE-UPDATE question where the user's answer changed over time. "
            "Mark `correct: true` ONLY IF the model gives the LATEST updated value matching the gold answer "
            "(mentioning the old value alongside the updated latest value is acceptable as long as the latest value is clearly identified)."
        )
    else:
        rubric = (
            "Mark `correct: true` if the model's response contains the exact correct answer or an unambiguous equivalent "
            "of the gold answer. For numeric/date/count questions, allow equivalent formatting (e.g., '3' vs 'three'), "
            "and for temporal-reasoning allow off-by-one day only if the user's reasoning is otherwise exact; otherwise require exact match."
        )

    judge_prompt = (
        f"{rubric}\n\n"
        f"Question: {question}\n"
        f"Gold Answer: {gold}\n"
        f"Model Response: {pred}\n\n"
        'Reply with ONLY a compact JSON object: {"correct": true|false, "reason": "<short 1-sentence justification>"}'
    )
    url = f"{spec.base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": spec.id,
        "messages": [
            {"role": "system", "content": "You are a strict, impartial benchmark grader. Output JSON only."},
            {"role": "user", "content": judge_prompt},
        ],
        "temperature": 0,
        "stream": False,
    }
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            if resp.status_code != 200:
                return False, f"judge_http_{resp.status_code}"
            data = resp.json()
            raw_content = str((((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or "").strip()
            m = re.search(r"\{.*\}", raw_content, re.S)
            parsed = json.loads(m.group(0) if m else raw_content)
            return bool(parsed.get("correct")), f"judge:{str(parsed.get('reason') or '')[:160]}"
    except Exception as exc:
        return False, f"judge_error:{exc}"


async def run_lme_arm(
    item: dict[str, Any],
    *,
    arm: str,
    provider_name: str,
    model: str,
    reasoning_effort: str | None = None,
    timeout_s: int = 180,
    judge_provider: str = "deepseek",
    judge_model: str = "deepseek-flash",
) -> LmeTrialRecord:
    """Run one LongMemEval question under `btr-mem`, `baseline-mem`, or `baseline-files`."""
    if arm not in ("btr-mem", "baseline-mem", "baseline-files"):
        raise ValueError(f"Unknown arm {arm!r}")

    with tempfile.TemporaryDirectory(prefix=f"lme_{arm}_") as td:
        root = Path(td)
        work_dir = root / "work"
        work_dir.mkdir()
        home_dir = ensure_home(root / "home")

        if arm == "btr-mem":
            ensure_builtin_shims(home_dir)
            n_events = seed_anonymized_memory_db(home_dir / "memory.db", item)
            prompt = (
                f"Today's date is {item['question_date']}.\n"
                "Answer the user's question accurately and concisely using the past conversation history "
                "stored in SQLite memory (accessible via `mem describe`, `mem search`, `mem session`, and `mem query`; "
                "past sessions have source='history' and exact UTC timestamps in `sessions.started_at` / `events.ts`).\n"
                "If the information is genuinely not mentioned anywhere in past conversations, clearly state "
                "that it was not mentioned / you do not have that information.\n\n"
                f"Question: {item['question']}"
            )
            custom_sys_prompt: str | None = None
            status_line = True
        elif arm == "baseline-mem":
            # Equal-DB control: plain ReAct shell agent given the exact same pre-indexed SQLite FTS5 DB!
            hist_db = work_dir / "history" / "memory.db"
            hist_db.parent.mkdir(parents=True, exist_ok=True)
            n_events = seed_anonymized_memory_db(hist_db, item)
            prompt = (
                f"Today's date is {item['question_date']}.\n"
                "Answer the user's question accurately and concisely using the SQLite database at `./history/memory.db`.\n"
                "Schema: `sessions(source, session_id, title, started_at, updated_at, meta_json)`, "
                "`events(id, source, session_id, seq, ts, event_type, role, content)`, and FTS5 table "
                "`events_fts(content, content='events', content_rowid='id')` (queryable via `sqlite3` or `python3`).\n"
                "Past sessions have `source='history'` and exact UTC timestamps in `started_at` / `ts`.\n"
                "If the information is genuinely not mentioned anywhere in past conversations, clearly state "
                "that it was not mentioned / you do not have that information.\n\n"
                f"Question: {item['question']}"
            )
            custom_sys_prompt = _BASELINE_SYSTEM_PROMPT
            status_line = False
        else:
            # Flat-file control: plain ReAct shell agent given flat `./history/sess_NNN.txt` + `index.tsv`!
            n_events = seed_anonymized_history_files(work_dir, item)
            prompt = (
                f"Today's date is {item['question_date']}.\n"
                "Answer the user's question accurately and concisely using the past conversation history "
                "stored in `./history/` (`./history/index.tsv` lists every session_id, date, UTC timestamp, and file path; "
                "full session transcripts are in `./history/sess_*.txt`).\n"
                "If the information is genuinely not mentioned anywhere in past conversations, clearly state "
                "that it was not mentioned / you do not have that information.\n\n"
                f"Question: {item['question']}"
            )
            custom_sys_prompt = _BASELINE_SYSTEM_PROMPT
            status_line = False

        cfg = Config(
            workdir=str(work_dir),
            provider=ProviderKind("gemini" if provider_name == "google" else provider_name),
            model=model,
            reasoning_effort=ReasoningEffort(reasoning_effort) if reasoning_effort else None,
            max_turns=15,
            provider_timeout_s=timeout_s,
            shell_timeout_s=30,
            status_line=status_line,
            cleanup_sessions=True,
        )
        shell = create_shell("bash", validate=True)
        provider = _make_http_provider(
            provider_name,
            model,
            home=Path.home() / ".btr",
            reasoning_effort=reasoning_effort,
            shell_name=shell.shell_name,
            timeout_s=timeout_s,
            prompt_text=custom_sys_prompt,
        )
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
                                if (arm == "btr-mem" and _MEM_CMD_RE.search(ev.call.command)) or (
                                    arm == "baseline-mem" and _SQLITE_CMD_RE.search(ev.call.command)
                                ):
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
            with contextlib.suppress(Exception):
                await provider.cleanup()

        wall_s = round(time.monotonic() - t0, 2)
        passed, grade_reason = await grade_lme_answer(
            question=str(item["question"]),
            category=str(item["_eval_category"]),
            gold_answer=str(item["answer"]),
            prediction=pred,
            judge_provider=judge_provider,
            judge_model=judge_model,
        )
        cost_usd = round(
            estimate_cost_usd(
                provider_name,
                model,
                input_tokens=in_tok,
                cached_tokens=cac_tok,
                output_tokens=out_tok,
            ),
            6,
        )

        return LmeTrialRecord(
            question_id=str(item["question_id"]),
            category=str(item["_eval_category"]),
            harness=arm,
            provider=provider_name,
            model=model,
            question=str(item["question"]),
            question_date=str(item["question_date"]),
            gold_answer=str(item["answer"]),
            prediction=pred.strip(),
            passed=passed,
            grade_reason=grade_reason,
            status=status,
            wall_s=wall_s,
            turns=turns,
            tool_calls=tool_calls,
            mem_calls=mem_calls,
            input_tokens=in_tok,
            cached_tokens=cac_tok,
            uncached_input_tokens=max(0, in_tok - cac_tok),
            output_tokens=out_tok,
            thinking_tokens=th_tok,
            cost_usd=cost_usd,
            haystack_sessions=len(item["haystack_sessions"]),
            haystack_events=n_events,
            error=err,
        )


async def _run_suite(args: argparse.Namespace) -> list[LmeTrialRecord]:
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    selected = select_balanced_questions(dataset, per_category=args.per_category)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    sem = asyncio.Semaphore(max(1, args.concurrency))
    write_lock = asyncio.Lock()
    results: list[LmeTrialRecord] = []

    async def _one(q_idx: int, item: dict[str, Any], arm: str) -> None:
        async with sem:
            rec = await run_lme_arm(
                item,
                arm=arm,
                provider_name=args.provider,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                timeout_s=args.timeout,
                judge_provider=args.judge_provider,
                judge_model=args.judge_model,
            )
            async with write_lock:
                results.append(rec)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                mark = "PASS" if rec.passed else "FAIL"
                print(
                    f"[{q_idx:02d}/{len(selected):02d}] {rec.category:<19} {arm:<14} {mark} "
                    f"{rec.wall_s:5.1f}s t={rec.turns:2d} in={rec.input_tokens:7,} ${rec.cost_usd:.4f} | {rec.grade_reason[:60]}",
                    file=sys.stderr,
                    flush=True,
                )

    print(
        f"Running leak-free LongMemEval-S v2: {len(selected)} questions x {len(arms)} arms ({', '.join(arms)}) "
        f"on {args.provider}/{args.model} (concurrency={args.concurrency})...",
        file=sys.stderr,
        flush=True,
    )
    tasks = [_one(idx, item, arm) for idx, item in enumerate(selected, 1) for arm in arms]
    await asyncio.gather(*tasks)
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run leak-free LongMemEval-S v2 3-arm benchmark with automated grader.")
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--provider", default="deepseek")
    p.add_argument("--model", default="deepseek-flash")
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--judge-provider", default="deepseek")
    p.add_argument("--judge-model", default="deepseek-flash")
    p.add_argument("--arms", default="btr-mem,baseline-mem,baseline-files")
    p.add_argument("--per-category", type=int, default=10)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    args = p.parse_args(argv)

    recs = asyncio.run(_run_suite(args))
    print(f"\nCompleted {len(recs)} trials -> {args.out}", file=sys.stderr)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        sub = [r for r in recs if r.harness == arm]
        if not sub:
            continue
        passed = sum(1 for r in sub if r.passed)
        tot_cost = sum(r.cost_usd for r in sub)
        avg_in = sum(r.input_tokens for r in sub) / len(sub)
        avg_wall = sum(r.wall_s for r in sub) / len(sub)
        print(
            f"  {arm:<15}: {passed:2d}/{len(sub)} ({100*passed/len(sub):5.1f}%) | "
            f"avg_in={avg_in:,.0f} | avg_wall={avg_wall:.1f}s | total_cost=${tot_cost:.4f}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
