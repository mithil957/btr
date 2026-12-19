"""JSONL benchmark telemetry aggregator and side-by-side comparison reporter."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "RunSummary",
    "format_comparison_markdown",
    "format_summary_markdown",
    "load_results_jsonl",
    "summarize_results",
]


@dataclass(slots=True, frozen=True, kw_only=True)
class RunSummary:
    """Aggregated capability, reliability, token/cache, latency, and `btr` behavioral metrics."""

    label: str
    tasks_total: int
    trials_total: int
    trials_per_task: int
    pass_at_1: float
    pass_pow_k: float
    overall_pass_rate: float
    total_wall_s: float
    mean_wall_s: float
    total_llm_wait_s: float
    total_shell_exec_s: float
    total_turns: int
    total_tool_calls: int
    total_input_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    total_thinking_tokens: int
    cache_hit_rate: float
    transcript_edits: int
    transcript_edit_errors: int
    transcript_rollbacks: int
    mem_invocations: int
    toolbox_invocations: int
    shell_timeouts: int
    shell_nonzero_exits: int
    shell_recovered_exits: int
    by_category: dict[str, dict[str, Any]]
    by_task: dict[str, dict[str, Any]]

    @property
    def total_uncached_input_tokens(self) -> int:
        """Full-price (non-cached) input tokens across all trials."""
        return max(0, self.total_input_tokens - self.total_cached_tokens)

    def estimated_cost_units(self, *, cached_weight: float = 0.10, output_weight: float = 6.0) -> float:
        """Normalized API cost in uncached-input-token equivalents (`output_tokens` already includes thinking)."""
        return (
            self.total_uncached_input_tokens
            + self.total_cached_tokens * cached_weight
            + self.total_output_tokens * output_weight
        )


def load_results_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load trial records from a benchmark results `.jsonl` file."""
    p = Path(path)
    records: list[dict[str, Any]] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            records.append(obj)
    return records


def summarize_results(records: list[dict[str, Any]], *, label: str = "") -> RunSummary:
    """Compute `pass@1`, `pass^k`, token/cache economics, latency split, and `btr` telemetry."""
    if not records:
        return RunSummary(
            label=label or "(empty)",
            tasks_total=0,
            trials_total=0,
            trials_per_task=0,
            pass_at_1=0.0,
            pass_pow_k=0.0,
            overall_pass_rate=0.0,
            total_wall_s=0.0,
            mean_wall_s=0.0,
            total_llm_wait_s=0.0,
            total_shell_exec_s=0.0,
            total_turns=0,
            total_tool_calls=0,
            total_input_tokens=0,
            total_cached_tokens=0,
            total_output_tokens=0,
            total_thinking_tokens=0,
            cache_hit_rate=0.0,
            transcript_edits=0,
            transcript_edit_errors=0,
            transcript_rollbacks=0,
            mem_invocations=0,
            toolbox_invocations=0,
            shell_timeouts=0,
            shell_nonzero_exits=0,
            shell_recovered_exits=0,
            by_category={},
            by_task={},
        )

    inferred_label = label or str(records[0].get("harness_label") or records[0].get("harness") or "run")
    by_task_trials: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat_trials: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        tid = str(rec.get("task_id") or "")
        cat = str(rec.get("category") or "uncategorized")
        by_task_trials[tid].append(rec)
        by_cat_trials[cat].append(rec)

    tasks_total = len(by_task_trials)
    trials_total = len(records)
    trials_per_task = max(len(v) for v in by_task_trials.values())

    trial1_passed = 0
    all_k_passed = 0
    by_task_summary: dict[str, dict[str, Any]] = {}
    for tid, tlist in sorted(by_task_trials.items()):
        tlist_sorted = sorted(tlist, key=lambda r: int(r.get("trial", 1)))
        p1 = bool(tlist_sorted[0].get("passed"))
        pk = all(bool(r.get("passed")) for r in tlist_sorted)
        if p1:
            trial1_passed += 1
        if pk:
            all_k_passed += 1
        by_task_summary[tid] = {
            "category": str(tlist_sorted[0].get("category") or ""),
            "trials": len(tlist_sorted),
            "passed_count": sum(1 for r in tlist_sorted if r.get("passed")),
            "pass_at_1": p1,
            "pass_pow_k": pk,
            "mean_wall_s": round(sum(float(r.get("wall_s") or 0.0) for r in tlist_sorted) / len(tlist_sorted), 2),
            "total_input_tokens": sum(int(r.get("input_tokens") or 0) for r in tlist_sorted),
            "total_cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in tlist_sorted),
        }

    by_category: dict[str, dict[str, Any]] = {}
    for cat, clist in sorted(by_cat_trials.items()):
        cat_tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in clist:
            cat_tasks[str(r.get("task_id") or "")].append(r)
        c_p1 = sum(1 for tl in cat_tasks.values() if sorted(tl, key=lambda r: int(r.get("trial", 1)))[0].get("passed"))
        c_pk = sum(1 for tl in cat_tasks.values() if all(bool(r.get("passed")) for r in tl))
        by_category[cat] = {
            "tasks": len(cat_tasks),
            "pass_at_1": c_p1 / len(cat_tasks),
            "pass_pow_k": c_pk / len(cat_tasks),
        }

    total_wall = sum(float(r.get("wall_s") or 0.0) for r in records)
    total_llm = sum(float(r.get("llm_wait_s") or 0.0) for r in records)
    total_shell = sum(float(r.get("shell_exec_s") or 0.0) for r in records)
    total_in = sum(int(r.get("input_tokens") or 0) for r in records)
    total_cached = sum(int(r.get("cached_tokens") or 0) for r in records)
    total_out = sum(int(r.get("output_tokens") or 0) for r in records)
    total_think = sum(int(r.get("thinking_tokens") or 0) for r in records)
    passed_trials = sum(1 for r in records if r.get("passed"))

    return RunSummary(
        label=inferred_label,
        tasks_total=tasks_total,
        trials_total=trials_total,
        trials_per_task=trials_per_task,
        pass_at_1=trial1_passed / tasks_total,
        pass_pow_k=all_k_passed / tasks_total,
        overall_pass_rate=passed_trials / trials_total,
        total_wall_s=round(total_wall, 3),
        mean_wall_s=round(total_wall / trials_total, 3),
        total_llm_wait_s=round(total_llm, 3),
        total_shell_exec_s=round(total_shell, 3),
        total_turns=sum(int(r.get("turns") or 0) for r in records),
        total_tool_calls=sum(int(r.get("tool_calls") or 0) for r in records),
        total_input_tokens=total_in,
        total_cached_tokens=total_cached,
        total_output_tokens=total_out,
        total_thinking_tokens=total_think,
        cache_hit_rate=(total_cached / total_in) if total_in > 0 else 0.0,
        transcript_edits=sum(int(r.get("transcript_edits") or 0) for r in records),
        transcript_edit_errors=sum(int(r.get("transcript_edit_errors") or 0) for r in records),
        transcript_rollbacks=sum(int(r.get("transcript_rollbacks") or 0) for r in records),
        mem_invocations=sum(int(r.get("mem_invocations") or 0) for r in records),
        toolbox_invocations=sum(int(r.get("toolbox_invocations") or 0) for r in records),
        shell_timeouts=sum(int(r.get("shell_timeouts") or 0) for r in records),
        shell_nonzero_exits=sum(int(r.get("shell_nonzero_exits") or 0) for r in records),
        shell_recovered_exits=sum(int(r.get("shell_recovered_exits") or 0) for r in records),
        by_category=by_category,
        by_task=by_task_summary,
    )


def format_summary_markdown(s: RunSummary) -> str:
    """Render a clean Markdown summary table for a single benchmark run."""
    lines = [
        f"### Benchmark Summary: `{s.label}`",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Tasks / Trials | {s.tasks_total} tasks ({s.trials_total} trials, k={s.trials_per_task}) |",
        f"| `pass@1` | {s.pass_at_1 * 100:.1f}% |",
        f"| `pass^{s.trials_per_task}` | {s.pass_pow_k * 100:.1f}% |",
        f"| Wall Time (total / mean) | {s.total_wall_s:.2f}s / {s.mean_wall_s:.2f}s |",
        f"| Latency Split (LLM / Shell) | {s.total_llm_wait_s:.2f}s / {s.total_shell_exec_s:.2f}s |",
        f"| Turns / Tool Calls | {s.total_turns} / {s.total_tool_calls} |",
        f"| Tokens (in / uncached / cached) | {s.total_input_tokens:,} / {s.total_uncached_input_tokens:,} / {s.total_cached_tokens:,} |",
        f"| Output Tokens (incl. thinking) | {s.total_output_tokens:,} (incl. {s.total_thinking_tokens:,} think) |",
        f"| Prompt Cache Hit Rate | {s.cache_hit_rate * 100:.1f}% |",
        f"| `btr` Telemetry (edits / errs / rollbacks) | {s.transcript_edits} / {s.transcript_edit_errors} / {s.transcript_rollbacks} |",
        f"| Tool Telemetry (`mem` / `toolbox` / timeouts / nonzero) | {s.mem_invocations} / {s.toolbox_invocations} / {s.shell_timeouts} / {s.shell_nonzero_exits} |",
    ]
    if s.by_task:
        lines.extend(["", "| Task | Category | Passed | Mean Wall | Input Tok | Cache % |", "| --- | --- | --- | --- | --- | --- |"])
        for tid, info in s.by_task.items():
            inp = int(info["total_input_tokens"])
            cac = int(info["total_cached_tokens"])
            cpct = f"{(cac / inp * 100):.0f}%" if inp > 0 else "—"
            mark = f"{info['passed_count']}/{info['trials']}"
            lines.append(
                f"| `{tid}` | {info['category']} | {mark} | {info['mean_wall_s']:.2f}s | {inp:,} | {cpct} |"
            )
    return "\n".join(lines)


def format_comparison_markdown(a: RunSummary, b: RunSummary) -> str:
    """Render a side-by-side Markdown diff table comparing two benchmark runs."""
    cost_a = a.estimated_cost_units()
    cost_b = b.estimated_cost_units()
    cost_delta_pct = f"{(cost_b - cost_a) / cost_a * 100:+.1f}%" if cost_a > 0 else "—"
    lines = [
        f"### Comparison: `{a.label}` vs `{b.label}`",
        "",
        f"| Metric | `{a.label}` | `{b.label}` | Delta (`{b.label}` - `{a.label}`) |",
        "| --- | --- | --- | --- |",
        f"| `pass@1` | {a.pass_at_1 * 100:.1f}% | {b.pass_at_1 * 100:.1f}% | {(b.pass_at_1 - a.pass_at_1) * 100:+.1f} pp |",
        f"| `pass^k` | {a.pass_pow_k * 100:.1f}% | {b.pass_pow_k * 100:.1f}% | {(b.pass_pow_k - a.pass_pow_k) * 100:+.1f} pp |",
        f"| Total Wall Time | {a.total_wall_s:.2f}s | {b.total_wall_s:.2f}s | {b.total_wall_s - a.total_wall_s:+.2f}s |",
        f"| LLM Wait / Shell Exec | {a.total_llm_wait_s:.2f}s / {a.total_shell_exec_s:.2f}s | {b.total_llm_wait_s:.2f}s / {b.total_shell_exec_s:.2f}s | {b.total_llm_wait_s - a.total_llm_wait_s:+.2f}s / {b.total_shell_exec_s - a.total_shell_exec_s:+.2f}s |",
        f"| Turns / Tool Calls | {a.total_turns} / {a.total_tool_calls} | {b.total_turns} / {b.total_tool_calls} | {b.total_turns - a.total_turns:+d} / {b.total_tool_calls - a.total_tool_calls:+d} |",
        f"| Input Tokens (total) | {a.total_input_tokens:,} | {b.total_input_tokens:,} | {b.total_input_tokens - a.total_input_tokens:+,} |",
        f"| Uncached Input Tokens | {a.total_uncached_input_tokens:,} | {b.total_uncached_input_tokens:,} | {b.total_uncached_input_tokens - a.total_uncached_input_tokens:+,} |",
        f"| Cached Tokens (Hit Rate) | {a.total_cached_tokens:,} ({a.cache_hit_rate * 100:.1f}%) | {b.total_cached_tokens:,} ({b.cache_hit_rate * 100:.1f}%) | {(b.cache_hit_rate - a.cache_hit_rate) * 100:+.1f} pp |",
        f"| Output Tokens (incl. thinking) | {a.total_output_tokens:,} ({a.total_thinking_tokens:,} think) | {b.total_output_tokens:,} ({b.total_thinking_tokens:,} think) | {b.total_output_tokens - a.total_output_tokens:+,} |",
        f"| Est. Cost Units (0.10x cache, 6x out) | {cost_a:,.0f} | {cost_b:,.0f} | {cost_delta_pct} |",
        f"| `mem` / `toolbox` / edits | {a.mem_invocations} / {a.toolbox_invocations} / {a.transcript_edits} | {b.mem_invocations} / {b.toolbox_invocations} / {b.transcript_edits} | — |",
    ]
    all_tasks = sorted(set(a.by_task) | set(b.by_task))
    if all_tasks:
        lines.extend(["", f"| Task | `{a.label}` | `{b.label}` | Wall A vs B |", "| --- | --- | --- | --- |"])
        for tid in all_tasks:
            ta = a.by_task.get(tid)
            tb = b.by_task.get(tid)
            sa = f"{ta['passed_count']}/{ta['trials']}" if ta else "—"
            sb = f"{tb['passed_count']}/{tb['trials']}" if tb else "—"
            wa = f"{ta['mean_wall_s']:.1f}s" if ta else "—"
            wb = f"{tb['mean_wall_s']:.1f}s" if tb else "—"
            lines.append(f"| `{tid}` | {sa} | {sb} | {wa} vs {wb} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchmarks.report", description="Summarize or compare btr benchmark JSONL logs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("summarize", help="Summarize a single results JSONL file")
    p_sum.add_argument("jsonl", help="Path to results .jsonl file")
    p_sum.add_argument("--label", default="", help="Optional label override")

    p_cmp = sub.add_parser("compare", help="Compare two results JSONL files side-by-side")
    p_cmp.add_argument("jsonl_a", help="Baseline results .jsonl file")
    p_cmp.add_argument("jsonl_b", help="Candidate results .jsonl file")
    p_cmp.add_argument("--label-a", default="", help="Optional label for baseline")
    p_cmp.add_argument("--label-b", default="", help="Optional label for candidate")

    args = p.parse_args(argv)
    if args.cmd == "summarize":
        summary = summarize_results(load_results_jsonl(args.jsonl), label=args.label)
        print(format_summary_markdown(summary))
        return 0
    if args.cmd == "compare":
        sum_a = summarize_results(load_results_jsonl(args.jsonl_a), label=args.label_a)
        sum_b = summarize_results(load_results_jsonl(args.jsonl_b), label=args.label_b)
        print(format_comparison_markdown(sum_a, sum_b))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
