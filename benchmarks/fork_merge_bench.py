"""Quantitative benchmark suite for `btr` Fork & Merge primitives (zero API cost, deterministic).

Measures four empirical axes:
  1. Wire-level KV-cache prefix preservation & projected fan-out input cost across
     OpenAI, Gemini, and Agy (plain, --worktree, --readonly, and grandchild forks).
  2. Merge-mode context bloat (`squash` vs `pruned` vs `cherry-pick` vs `replay`)
     across 1, 4, and 8 noisy debugging branches.
  3. Warm append-only merge vs cache-busting history rewrite overhead on Turn T+1.
  4. Wall-clock fork, git worktree (serial & N=4 parallel), temp-index diff, and
     atomic git-apply+cleanup latencies across 50-, 250-, and 1,000-file git repos.

Usage:
    uv run python -m benchmarks.fork_merge_bench [--json] [--quick]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from btr import session_ops
from btr.config import Config
from btr.engine import format_session_header, project_provider_items, provider_shell_name_for_session
from btr.models import resolve_model_spec
from btr.providers.gemini import build_gemini_request_body
from btr.providers.openai_compat import build_openai_request_body
from btr.session import Session, SessionStore
from btr.shell import PosixBashExecutor
from btr.transcript import serialize_items
from btr.types import AssistantItem, HarnessNote, ToolCall, ToolResultItem, TranscriptItem, UserItem


class _StubShell(PosixBashExecutor):
    def __init__(self, *, shell_name: str = "bash -c", is_readonly: bool = False) -> None:
        super().__init__()
        self.shell_name = shell_name
        self.is_readonly = is_readonly

def _lcp_bytes(a: bytes, b: bytes) -> int:
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def _canonical_openai(session: Session, shell_name: str, model_id: str = "gpt-5.4") -> tuple[bytes, str]:
    header = format_session_header(session, _StubShell(shell_name=shell_name, is_readonly=shell_name.startswith('readonly-')))
    items = project_provider_items(session, _StubShell(shell_name=shell_name, is_readonly=shell_name.startswith('readonly-')), session.transcript.items)
    spec = resolve_model_spec("openai", model_id, home=session.home)
    prompt_shell = provider_shell_name_for_session(session, _StubShell(shell_name=shell_name, is_readonly=shell_name.startswith('readonly-')))
    body = build_openai_request_body(
        items,
        spec=spec,
        session_header=header,
        shell_name=prompt_shell,
    )
    payload = json.dumps(
        {"model": body["model"], "tools": body["tools"], "messages": body["messages"]},
        sort_keys=False,
        ensure_ascii=False,
    ).encode()
    return payload, str(body.get("prompt_cache_key", ""))


def _canonical_gemini(session: Session, shell_name: str, model_id: str = "gemini-3.1-pro-preview") -> bytes:
    header = format_session_header(session, _StubShell(shell_name=shell_name, is_readonly=shell_name.startswith('readonly-')))
    items = project_provider_items(session, _StubShell(shell_name=shell_name, is_readonly=shell_name.startswith('readonly-')), session.transcript.items)
    spec = resolve_model_spec("gemini", model_id, home=session.home)
    prompt_shell = provider_shell_name_for_session(session, _StubShell(shell_name=shell_name, is_readonly=shell_name.startswith('readonly-')))
    body = build_gemini_request_body(
        items,
        session_header=header,
        shell_name=prompt_shell,
        spec=spec,
    )
    return json.dumps(
        {
            "systemInstruction": body["systemInstruction"],
            "tools": body["tools"],
            "contents": body["contents"],
        },
        sort_keys=False,
        ensure_ascii=False,
    ).encode()


def _canonical_agy(session: Session, shell_name: str) -> bytes:
    header = format_session_header(session, _StubShell(shell_name=shell_name, is_readonly=shell_name.startswith('readonly-')))
    items = project_provider_items(session, _StubShell(shell_name=shell_name, is_readonly=shell_name.startswith('readonly-')), session.transcript.items)
    return f"{header.strip()}\n\n{serialize_items(items)}".encode()


def _seed_parent_items(target_tokens: int) -> list[TranscriptItem]:
    """Build a realistic multi-turn coding transcript totaling ~target_tokens (~4 chars/tok)."""
    target_chars = target_tokens * 4
    items: list[TranscriptItem] = [
        UserItem(id="u_0", content="Audit the repository architecture and trace the request lifecycle."),
    ]
    chars = len(items[0].content)
    turn = 1
    while chars < target_chars:
        cid = f"c_seed_{turn:03d}"
        asst = AssistantItem(
            id=f"a_{turn:03d}",
            content=f"Inspecting module batch {turn} to map state transitions and call paths.",
            tool_calls=(
                ToolCall(
                    id=cid,
                    name="shell",
                    command=f"nl -ba src/module_{turn:03d}.py",
                    description=f"Read module_{turn:03d}.py",
                ),
            ),
        )
        # Fill ~2,800 chars (~700 tok) per tool read
        chunk = (
            f"# module_{turn:03d}.py — core handler implementation\n"
            + "".join(
                f"def handler_{turn}_{j}(state: dict, payload: bytes) -> int: return len(payload) + {j}\n"
                for j in range(36)
            )
        )
        tr = ToolResultItem(
            id=f"tr_{turn:03d}",
            call_id=cid,
            command=f"nl -ba src/module_{turn:03d}.py",
            exit_code=0,
            output=chunk,
        )
        items.extend([asst, tr])
        chars += len(asst.content) + len(chunk)
        turn += 1
    items.append(AssistantItem(id="a_final", content="Architecture audit complete; ready to branch."))
    items.append(HarnessNote(id="h_meter", content=f"[btr] turn {turn} | context {target_tokens:,} tokens"))
    return items


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _init_synthetic_repo(repo: Path, n_files: int) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "bench@btr.local")
    _git(repo, "config", "user.name", "BTR Bench")
    pkg = repo / "pkg"
    pkg.mkdir(exist_ok=True)
    for i in range(n_files):
        sub = pkg / f"dir_{i % 10}"
        sub.mkdir(exist_ok=True)
        (sub / f"mod_{i:04d}.py").write_text(
            f"VALUE_{i} = {i}\ndef compute_{i}(x: int) -> int:\n    return x + VALUE_{i}\n",
            encoding="utf-8",
        )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", f"seed {n_files} files")


def bench_kv_cache_and_cost(context_depths: list[int]) -> dict[str, Any]:
    """Bench 1: Wire-level prefix overlap & projected USD cost for N=1,4,8 fan-outs."""
    rows: list[dict[str, Any]] = []
    # Representative published pricing ($/MTok): uncached vs cached input (90% cache discount)
    openai_in, openai_cached = 2.50, 0.25
    gemini_in, gemini_cached = 2.00, 0.20

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = root / "repo"
        _init_synthetic_repo(repo, n_files=20)

        for depth_tok in context_depths:
            home = root / f"home_{depth_tok}"
            store = SessionStore(home)
            seed_items = _seed_parent_items(depth_tok)
            with store.create(Config(workdir=str(repo)), title=f"Parent-{depth_tok}", shell="bash -c") as parent:
                parent.append_transcript(seed_items, reason="seed")
                p_oai, p_key = _canonical_openai(parent, "bash -c")
                p_gem = _canonical_gemini(parent, "bash -c")
                p_agy = _canonical_agy(parent, "bash -c")

                variants = [
                    ("cache_plain", True, False, "bash -c"),
                    ("cache_worktree", True, True, "bash -c"),
                    ("cache_readonly", True, False, "readonly-seatbelt bash -c"),
                    ("no_cache_baseline", False, False, "bash -c"),
                ]
                for vname, preserve, use_wt, child_shell in variants:
                    with session_ops.fork(
                        store,
                        parent,
                        title=f"{vname}-{depth_tok}",
                        preserve_cache=preserve,
                        worktree=use_wt,
                    ) as child:
                        child.append_transcript(
                            [UserItem(id="u_branch", content="Investigate hypothesis X and propose a patch.")],
                            reason="branch_prompt",
                        )
                        c_oai, c_key = _canonical_openai(child, child_shell)
                        c_gem = _canonical_gemini(child, child_shell)
                        c_agy = _canonical_agy(child, child_shell)

                        oai_pct = round(100.0 * _lcp_bytes(p_oai, c_oai) / max(1, len(p_oai)), 2)
                        gem_pct = round(100.0 * _lcp_bytes(p_gem, c_gem) / max(1, len(p_gem)), 2)
                        agy_pct = round(100.0 * _lcp_bytes(p_agy, c_agy) / max(1, len(p_agy)), 2)
                        key_match = p_key == c_key

                        # Effective cached tokens per branch turn-1 (parent tokens * prefix hit if cache key matches)
                        hit_frac = (oai_pct / 100.0) if key_match else 0.0
                        gem_frac = gem_pct / 100.0
                        prompt_delta_tok = 60  # boundary + branch prompt

                        def _cost_usd(
                            n_branches: int,
                            in_rate: float,
                            c_rate: float,
                            frac: float,
                            *,
                            d_tok: int = depth_tok,
                            delta_tok: int = prompt_delta_tok,
                        ) -> float:
                            cached_tok = d_tok * frac
                            uncached_tok = d_tok * (1.0 - frac) + delta_tok
                            return n_branches * (cached_tok * c_rate + uncached_tok * in_rate) / 1_000_000.0

                        rows.append(
                            {
                                "context_tokens": depth_tok,
                                "variant": vname,
                                "openai_prefix_pct": oai_pct,
                                "openai_key_match": key_match,
                                "gemini_prefix_pct": gem_pct,
                                "agy_prefix_pct": agy_pct,
                                "openai_n4_usd": round(_cost_usd(4, openai_in, openai_cached, hit_frac), 5),
                                "openai_n8_usd": round(_cost_usd(8, openai_in, openai_cached, hit_frac), 5),
                                "gemini_n4_usd": round(_cost_usd(4, gemini_in, gemini_cached, gem_frac), 5),
                                "gemini_n8_usd": round(_cost_usd(8, gemini_in, gemini_cached, gem_frac), 5),
                            }
                        )
    return {"rows": rows}


def bench_merge_mode_bloat(branch_counts: list[int]) -> dict[str, Any]:
    """Bench 2: Token bloat & % savings of squash vs pruned vs cherry-pick vs replay."""
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for n_branches in branch_counts:
            home = root / f"home_m_{n_branches}"
            store = SessionStore(home)
            with store.create(Config(workdir=str(root)), title="Parent") as parent:
                parent.append_transcript(_seed_parent_items(8_000), reason="seed")
                branch_ids: list[str] = []
                for b in range(n_branches):
                    with session_ops.fork(store, parent, title=f"Debug-{b + 1}") as br:
                        noisy_log = f"TRACE branch {b + 1}: " + ("x=42 detail_line_payload\n" * 340)  # ~8.5k chars
                        br.append_transcript(
                            [
                                UserItem(id=f"ub_{b}_1", content=f"Debug failure mode {b + 1}"),
                                AssistantItem(
                                    id=f"ab_{b}_1",
                                    content=f"Running verbose pytest trace for hypothesis {b + 1}.",
                                    tool_calls=(
                                        ToolCall(
                                            id=f"cb_{b}_1",
                                            name="shell",
                                            command=f"pytest -vv tests/test_mod_{b}.py",
                                            description="Run verbose test trace",
                                        ),
                                    ),
                                ),
                                ToolResultItem(
                                    id=f"trb_{b}_1",
                                    call_id=f"cb_{b}_1",
                                    command=f"pytest -vv tests/test_mod_{b}.py",
                                    exit_code=1,
                                    output=noisy_log,
                                ),
                                AssistantItem(
                                    id=f"ab_{b}_2",
                                    content=f"Found root cause #{b + 1}: off-by-one boundary in parser; verified fix.",
                                    tool_calls=(
                                        ToolCall(
                                            id=f"cb_{b}_2",
                                            name="shell",
                                            command=f"pytest -q tests/test_mod_{b}.py",
                                            description="Verify fix",
                                        ),
                                    ),
                                ),
                                ToolResultItem(
                                    id=f"trb_{b}_2",
                                    call_id=f"cb_{b}_2",
                                    command=f"pytest -q tests/test_mod_{b}.py",
                                    exit_code=0,
                                    output="1 passed in 0.04s\n" + ("debug_summary_line\n" * 160),
                                ),
                                AssistantItem(
                                    id=f"ab_{b}_3",
                                    content=f"Root cause #{b + 1} confirmed and fixed; all tests pass.",
                                ),
                            ],
                            reason="debug_turns",
                        )
                        branch_ids.append(br.session_id)

                # Measure dry-run token costs for squash, pruned, replay (plus single-branch cherry-pick)
                opened = [store.open_readonly(bid) for bid in branch_ids]
                try:
                    if n_branches == 1:
                        r_sq = session_ops.merge(parent, opened[0], mode="squash", dry_run=True)
                        r_pr = session_ops.merge(parent, opened[0], mode="pruned", dry_run=True)
                        r_rp = session_ops.merge(parent, opened[0], mode="replay", dry_run=True)
                        r_cp = session_ops.merge(parent, opened[0], mode="replay", items_spec="5", dry_run=True)
                        sq_tok, pr_tok, rp_tok, cp_tok = (
                            r_sq.est_tokens_added,
                            r_pr.est_tokens_added,
                            r_rp.est_tokens_added,
                            r_cp.est_tokens_added,
                        )
                    else:
                        m_sq = session_ops.merge_many(parent, opened, mode="squash", dry_run=True)
                        m_pr = session_ops.merge_many(parent, opened, mode="pruned", dry_run=True)
                        m_rp = session_ops.merge_many(parent, opened, mode="replay", dry_run=True)
                        sq_tok, pr_tok, rp_tok, cp_tok = (
                            m_sq.est_tokens_added,
                            m_pr.est_tokens_added,
                            m_rp.est_tokens_added,
                            None,
                        )
                finally:
                    for br in opened:
                        br.close()

                rows.append(
                    {
                        "branches": n_branches,
                        "squash_tokens": sq_tok,
                        "pruned_tokens": pr_tok,
                        "replay_tokens": rp_tok,
                        "cherry_pick_tokens": cp_tok,
                        "squash_saved_pct": round(100.0 * (1.0 - sq_tok / max(1, rp_tok)), 1),
                        "pruned_saved_pct": round(100.0 * (1.0 - pr_tok / max(1, rp_tok)), 1),
                    }
                )
    return {"rows": rows}


def bench_warm_append_only_merge() -> dict[str, Any]:
    """Bench 3: Post-merge Turn T+1 cache preservation & stateful delta transmission."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = SessionStore(root / "home")
        with store.create(Config(workdir=str(root)), title="WarmParent") as parent:
            parent.append_transcript(_seed_parent_items(20_000), reason="seed")
            v_before = parent.transcript.version
            n_before = len(parent.transcript.items)
            digest_before = parent.transcript.prefix_digest(n_before)
            pre_oai, pre_key = _canonical_openai(parent, "bash -c")

            with session_ops.fork(store, parent, title="Branch") as br:
                br.append_transcript(
                    [
                        UserItem(id="ub1", content="Check edge case"),
                        AssistantItem(id="ab1", content="Confirmed edge case: empty list returns 0."),
                    ],
                    reason="branch",
                )
                br_sid = br.session_id

            with store.open_readonly(br_sid) as br_ro:
                m_res = session_ops.merge(parent, br_ro, mode="squash")

            v_after = parent.transcript.version
            digest_after = parent.transcript.prefix_digest(n_before)
            post_oai, post_key = _canonical_openai(parent, "bash -c")
            lcp = _lcp_bytes(pre_oai, post_oai)
            return {
                "version_unchanged": v_before == v_after,
                "prefix_digest_stable": digest_before == digest_after,
                "cache_key_stable": pre_key == post_key,
                "pre_merge_bytes": len(pre_oai),
                "post_merge_bytes": len(post_oai),
                "shared_prefix_bytes": lcp,
                "shared_prefix_pct": round(100.0 * lcp / max(1, len(pre_oai)), 2),
                "stateful_delta_tokens": m_res.est_tokens_added,
                "full_reset_retransmit_tokens": len(post_oai) // 4,
            }


@dataclass
class _TimingStats:
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, float]:
        return {
            "median_ms": round(self.median_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "min_ms": round(self.min_ms, 2),
            "max_ms": round(self.max_ms, 2),
        }


def _summarize_ms(samples_s: list[float]) -> _TimingStats:
    ms = sorted(x * 1000.0 for x in samples_s)
    p95_idx = min(len(ms) - 1, int(0.95 * len(ms)))
    return _TimingStats(
        median_ms=statistics.median(ms),
        p95_ms=ms[p95_idx],
        min_ms=ms[0],
        max_ms=ms[-1],
    )


def bench_fork_and_worktree_latency(file_counts: list[int], trials: int) -> dict[str, Any]:
    """Bench 4: Wall-clock latency of session fork, git worktree (serial & N=4 parallel), diff, and git-apply."""
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for n_files in file_counts:
            repo = root / f"repo_{n_files}"
            home = root / f"home_{n_files}"
            _init_synthetic_repo(repo, n_files=n_files)
            store = SessionStore(home)
            with store.create(Config(workdir=str(repo)), title=f"Repo-{n_files}") as parent:
                parent.append_transcript(_seed_parent_items(5_000), reason="seed")
                parent_sid = parent.session_id

            session_fork_times: list[float] = []
            wt_serial_times: list[float] = []
            diff_times: list[float] = []
            apply_cleanup_times: list[float] = []

            for t in range(trials):
                # 1. Session-only fork
                t0 = time.perf_counter()
                with store.open_readonly(parent_sid) as p_ro, session_ops.fork(store, p_ro, title=f"sf-{t}"):
                    pass
                session_fork_times.append(time.perf_counter() - t0)

                # 2. Coupled git worktree fork (serial)
                t0 = time.perf_counter()
                with store.open_readonly(parent_sid) as p_ro, session_ops.fork(
                    store, p_ro, title=f"wt-{t}", worktree=True
                ) as br:
                    wt_path = Path(br.meta.worktree_path)
                    br_sid = br.session_id
                    br.append_transcript(
                        [UserItem(id=f"u_{t}", content="edit"), AssistantItem(id=f"a_{t}", content="done")],
                        reason="turn",
                    )
                wt_serial_times.append(time.perf_counter() - t0)

                # Edit one file in worktree
                target_file = wt_path / "pkg" / "dir_0" / "mod_0000.py"
                target_file.write_text(f"VALUE_0 = {100 + t}\n", encoding="utf-8")

                # 3. Unified diff (temp GIT_INDEX_FILE snapshot)
                t0 = time.perf_counter()
                with store.open_readonly(parent_sid) as p_ro, store.open_readonly(br_sid) as b_ro:
                    d = session_ops.diff_branch(p_ro, b_ro)
                    assert d.git_diff is not None and d.git_diff.has_changes
                diff_times.append(time.perf_counter() - t0)

                # 4. Atomic git-apply + worktree cleanup + branch delete
                t0 = time.perf_counter()
                with store.open(parent_sid) as p_rw, store.open_readonly(br_sid) as b_ro:
                    session_ops.merge(
                        p_rw,
                        b_ro,
                        mode="squash",
                        git_action="apply",
                        cleanup_worktree=True,
                        force_cleanup=True,
                        delete_branch=True,
                    )
                apply_cleanup_times.append(time.perf_counter() - t0)
                # Reset parent repo working tree for next clean trial
                _git(repo, "checkout", "--", ".")

            # 5. Parallel N=4 flock-coordinated worktree creation
            def _make_one(
                idx: int,
                *,
                s: SessionStore = store,
                pid: str = parent_sid,
            ) -> tuple[str, str]:
                with s.open_readonly(pid) as p_ro, session_ops.fork(
                    s, p_ro, title=f"par-{idx}", worktree=True
                ) as br:
                    return br.session_id, br.meta.worktree_path

            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                created = list(pool.map(_make_one, range(4)))
            par4_total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            # Clean up parallel worktrees
            from btr.worktree import remove_git_worktree

            for _sid, wtp in created:
                remove_git_worktree(wtp, force=True, delete_branch=True, home=home)

            rows.append(
                {
                    "repo_files": n_files,
                    "trials": trials,
                    "session_fork": _summarize_ms(session_fork_times).to_dict(),
                    "worktree_fork_serial": _summarize_ms(wt_serial_times).to_dict(),
                    "worktree_fork_parallel_4_total_ms": par4_total_ms,
                    "diff_branch_temp_index": _summarize_ms(diff_times).to_dict(),
                    "merge_git_apply_cleanup": _summarize_ms(apply_cleanup_times).to_dict(),
                }
            )
    return {"rows": rows}


def format_markdown(results: dict[str, Any]) -> str:
    lines: list[str] = ["# `btr` Fork & Merge Quantitative Benchmark Report", ""]

    lines.append("## 1. Wire-Level KV Prefix Cache & Projected Fan-Out Input Cost")
    lines.append(
        "| Context | Variant | OpenAI LCP% | Key Match | Gemini LCP% | Agy LCP% | OpenAI N=4 | OpenAI N=8 | Gemini N=8 |"
    )
    lines.append("|---:|---|---:|:---:|---:|---:|---:|---:|---:|")
    for r in results["kv_cache"]["rows"]:
        lines.append(
            f"| {r['context_tokens']:,} tok | `{r['variant']}` | {r['openai_prefix_pct']:.1f}% | "
            f"{'yes' if r['openai_key_match'] else 'NO'} | {r['gemini_prefix_pct']:.1f}% | "
            f"{r['agy_prefix_pct']:.1f}% | ${r['openai_n4_usd']:.4f} | ${r['openai_n8_usd']:.4f} | "
            f"${r['gemini_n8_usd']:.4f} |"
        )
    lines.append("")

    lines.append("## 2. Merge Mode Context Bloat (Noisy Debugging Branches)")
    lines.append("| Branches | `squash` | `pruned` | `replay` | `cherry-pick` | `squash` Saved | `pruned` Saved |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for r in results["merge_bloat"]["rows"]:
        cp = f"{r['cherry_pick_tokens']:,} tok" if r["cherry_pick_tokens"] is not None else "—"
        lines.append(
            f"| {r['branches']} | {r['squash_tokens']:,} tok | {r['pruned_tokens']:,} tok | "
            f"{r['replay_tokens']:,} tok | {cp} | {r['squash_saved_pct']:.1f}% | {r['pruned_saved_pct']:.1f}% |"
        )
    lines.append("")

    w = results["warm_merge"]
    lines.append("## 3. Warm Append-Only Merge (20k-Token Parent -> Turn T+1)")
    lines.append(
        f"- `transcript.version` unchanged: **{w['version_unchanged']}** | "
        f"`prefix_digest` stable: **{w['prefix_digest_stable']}** | "
        f"`prompt_cache_key` stable: **{w['cache_key_stable']}**"
    )
    lines.append(
        f"- Wire shared prefix: **{w['shared_prefix_pct']:.2f}%** "
        f"({w['shared_prefix_bytes']:,} / {w['pre_merge_bytes']:,} B)"
    )
    lines.append(
        f"- Stateful delta transmitted: **~{w['stateful_delta_tokens']:,} tok** vs full-reset retransmit "
        f"**~{w['full_reset_retransmit_tokens']:,} tok** "
        f"(**{100.0 * (1.0 - w['stateful_delta_tokens'] / max(1, w['full_reset_retransmit_tokens'])):.1f}%** saved)"
    )
    lines.append("")

    lines.append("## 4. Fork & Git Worktree Wall-Clock Latency (Median / p95 ms)")
    lines.append(
        "| Repo Size | Session Fork | Worktree Fork (1x) | Parallel 4x Worktrees (Total) | `diff_branch` (Temp Index) | `merge --git-apply --cleanup` |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in results["latency"]["rows"]:
        sf = r["session_fork"]
        wf = r["worktree_fork_serial"]
        df = r["diff_branch_temp_index"]
        mg = r["merge_git_apply_cleanup"]
        lines.append(
            f"| {r['repo_files']:,} files | {sf['median_ms']:.1f} / {sf['p95_ms']:.1f} ms | "
            f"{wf['median_ms']:.1f} / {wf['p95_ms']:.1f} ms | {r['worktree_fork_parallel_4_total_ms']:.1f} ms | "
            f"{df['median_ms']:.1f} / {df['p95_ms']:.1f} ms | {mg['median_ms']:.1f} / {mg['p95_ms']:.1f} ms |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Quantitative benchmark suite for btr fork & merge primitives.")
    p.add_argument("--json", action="store_true", help="Print JSON payload instead of Markdown tables")
    p.add_argument("--quick", action="store_true", help="Run smaller context/file sweep for fast smoke checks")
    args = p.parse_args(argv)

    depths = [5_000, 20_000] if args.quick else [5_000, 20_000, 50_000, 100_000]
    branch_counts = [1, 4] if args.quick else [1, 4, 8]
    file_counts = [50, 250] if args.quick else [50, 250, 1_000]
    trials = 2 if args.quick else 5

    results = {
        "kv_cache": bench_kv_cache_and_cost(depths),
        "merge_bloat": bench_merge_mode_bloat(branch_counts),
        "warm_merge": bench_warm_append_only_merge(),
        "latency": bench_fork_and_worktree_latency(file_counts, trials=trials),
    }

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_markdown(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
