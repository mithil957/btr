"""Built-in `ctx` CLI for inspecting and safely pruning `btr`'s editable `transcript.json`."""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from .config import write_json_atomic
from .transcript import TranscriptValidationError, parse_transcript
from .types import (
    AssistantItem,
    CustomItem,
    HarnessNote,
    ToolResultItem,
    TranscriptItem,
    UserItem,
)

__all__ = [
    "ItemStat",
    "PrunePlan",
    "build_parser",
    "compute_stats",
    "main",
    "parse_index_spec",
    "plan_prune",
]


@dataclass(slots=True, frozen=True, kw_only=True)
class ItemStat:
    index: int
    role: str
    item_id: str
    chars: int
    est_tokens: int
    pct: float
    preview: str


@dataclass(slots=True, frozen=True, kw_only=True)
class PrunePlan:
    selected_indices: tuple[int, ...]
    mode: str  # "tool_output" | "range_collapse"
    new_items: tuple[TranscriptItem, ...]
    items_before: int
    items_after: int
    chars_before: int
    chars_after: int
    dropped_attachments: int = 0


def _resolve_transcript_path(explicit: str | None) -> Path:
    raw = explicit if explicit is not None else os.environ.get("BTR_TRANSCRIPT")
    if not raw or not raw.strip():
        raise FileNotFoundError(
            "transcript path not specified (pass `--transcript <path>` or run inside a `btr` session with `$BTR_TRANSCRIPT`)"
        )
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"transcript.json not found at {path}")
    return path


def _item_id_and_preview(item: TranscriptItem) -> tuple[str, str]:
    match item:
        case UserItem(id=iid, content=content):
            return iid, content
        case AssistantItem(id=iid, content=content, tool_calls=calls):
            parts: list[str] = []
            if content.strip():
                parts.append(content.strip())
            if calls:
                descs = ", ".join(tc.description or tc.command for tc in calls[:3])
                more = f" (+{len(calls) - 3} more)" if len(calls) > 3 else ""
                parts.append(f"[{len(calls)} tool_call(s): {descs}{more}]")
            return iid, " ".join(parts)
        case ToolResultItem(id=iid, call_id=cid, command=cmd, exit_code=rc, output=out):
            first = out.strip().splitlines()[0] if out.strip() else ""
            head = f"call={cid} exit={rc}" + (f" $ {cmd}" if cmd else "")
            return iid, f"{head} | {first}" if first else head
        case HarnessNote(id=iid, content=content):
            return iid, content
        case CustomItem(role=role, data=data):
            raw_id = str(data.get("id") or "")
            content = data.get("content")
            text = content if isinstance(content, str) else json.dumps(dict(data), ensure_ascii=False)
            return raw_id or role, text
        case _ as unreachable:
            assert_never(unreachable)


def _collapse_ws(text: str, limit: int = 80) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= limit:
        return flat
    return flat[: max(1, limit - 1)] + "…"


def _item_chars(item: TranscriptItem) -> int:
    return len(json.dumps(item.to_dict(), ensure_ascii=False, separators=(",", ":")))


def compute_stats(items: Sequence[TranscriptItem]) -> tuple[list[ItemStat], int, int]:
    """Compute per-item and total char / approximate-token statistics for *items*."""
    sizes = [_item_chars(it) for it in items]
    total_chars = sum(sizes)
    stats: list[ItemStat] = []
    for idx, (item, ch) in enumerate(zip(items, sizes, strict=True)):
        iid, raw_prev = _item_id_and_preview(item)
        pct = (ch / total_chars * 100.0) if total_chars > 0 else 0.0
        est_tok = max(1, ch // 4) if ch > 0 else 0
        stats.append(
            ItemStat(
                index=idx,
                role=item.role,
                item_id=iid,
                chars=ch,
                est_tokens=est_tok,
                pct=round(pct, 1),
                preview=_collapse_ws(raw_prev, limit=76),
            )
        )
    total_tokens = max(1, total_chars // 4) if total_chars > 0 else 0
    return stats, total_chars, total_tokens


def parse_index_spec(spec: str, length: int) -> list[int]:
    """Parse an inclusive 0-based index spec like `4`, `3:8`, `3-8`, `1,4:6` into sorted unique indices."""
    raw = spec.strip()
    if not raw:
        raise ValueError("index spec cannot be empty")
    if length <= 0:
        raise ValueError("transcript has no items")

    chosen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        sep = ":" if ":" in tok else ("-" if "-" in tok and not tok.startswith("-") else None)
        if sep is not None:
            left_s, right_s = tok.split(sep, 1)
            left_s, right_s = left_s.strip(), right_s.strip()
            try:
                start = int(left_s) if left_s else 0
                end = int(right_s) if right_s else (length - 1)
            except ValueError as exc:
                raise ValueError(f"invalid range {tok!r} in index spec {spec!r}") from exc
            if start < 0 or end < 0 or start > end or end >= length:
                raise ValueError(f"range {tok!r} out of bounds for transcript of length {length} (valid: 0..{length - 1})")
            chosen.update(range(start, end + 1))
        else:
            try:
                idx = int(tok)
            except ValueError as exc:
                raise ValueError(f"invalid index {tok!r} in index spec {spec!r}") from exc
            if idx < 0 or idx >= length:
                raise ValueError(f"index {idx} out of bounds for transcript of length {length} (valid: 0..{length - 1})")
            chosen.add(idx)

    if not chosen:
        raise ValueError(f"index spec {spec!r} matched no items")
    return sorted(chosen)


def _group_contiguous(indices: Sequence[int]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            spans.append((start, prev))
            start = prev = idx
    spans.append((start, prev))
    return spans


def plan_prune(
    items: Sequence[TranscriptItem],
    indices: Sequence[int],
    *,
    summary: str,
) -> PrunePlan:
    """Build a schema- and pairing-safe prune plan over *items*."""
    clean_summary = summary.strip()
    if not clean_summary:
        raise ValueError("--summary cannot be empty")
    selected = sorted(set(indices))
    if not selected:
        raise ValueError("no items selected to prune")
    selected_set = set(selected)
    chars_before = sum(_item_chars(it) for it in items)

    # Mode 1: Every selected item is a `ToolResultItem` -> preserve strict `role="tool"` + `call_id` pairing
    # and replace ONLY `output` with a concise pruned placeholder.
    if all(isinstance(items[i], ToolResultItem) for i in selected):
        new_items: list[TranscriptItem] = []
        dropped_attachments = 0
        for idx, item in enumerate(items):
            if idx in selected_set and isinstance(item, ToolResultItem):
                dropped_attachments += len(item.attachments)
                where = f"{item.output_path} / memory.db" if item.output_path else "memory.db"
                pruned_out = f"[pruned: {clean_summary} — full output in {where}]"
                new_items.append(
                    ToolResultItem(
                        id=item.id,
                        call_id=item.call_id,
                        command=item.command,
                        exit_code=item.exit_code,
                        output=pruned_out,
                        output_path=item.output_path,
                    )
                )
            else:
                new_items.append(item)
        chars_after = sum(_item_chars(it) for it in new_items)
        return PrunePlan(
            selected_indices=tuple(selected),
            mode="tool_output",
            new_items=tuple(new_items),
            items_before=len(items),
            items_after=len(new_items),
            chars_before=chars_before,
            chars_after=chars_after,
            dropped_attachments=dropped_attachments,
        )

    # Mode 2: Range / multi-role collapse -> verify no `tool_call` <-> `tool` pair crosses the boundary!
    # Pair each ToolResultItem with its matching preceding AssistantItem call via FIFO queue per call_id
    # so duplicate call_ids across turns cannot hide boundary splits.
    open_calls: dict[str, collections.deque[int]] = collections.defaultdict(collections.deque)
    paired_edges: list[tuple[str, int, int]] = []
    for idx, item in enumerate(items):
        if isinstance(item, AssistantItem):
            for tc in item.tool_calls:
                if tc.id:
                    open_calls[tc.id].append(idx)
        elif isinstance(item, ToolResultItem) and item.call_id:
            q = open_calls.get(item.call_id)
            if q:
                a_idx = q.popleft()
                paired_edges.append((item.call_id, a_idx, idx))

    for cid, a_idx, t_idx in paired_edges:
        a_in = a_idx in selected_set
        t_in = t_idx in selected_set
        if a_in and not t_in:
            raise ValueError(
                f"refusing to split tool_call/tool_result pair {cid!r}: assistant item[{a_idx}] is selected "
                f"but tool result item [{t_idx}] remains outside selection (include it in the range)"
            )
        if not a_in and t_in:
            raise ValueError(
                f"refusing to split tool_call/tool_result pair {cid!r}: tool result item [{t_idx}] is selected "
                f"but assistant item[{a_idx}] remains outside selection "
                "(either include the assistant item or prune only the tool result item(s))"
            )

    dropped_attachments = sum(
        len(it.attachments) for i in selected if isinstance((it := items[i]), ToolResultItem)
    )

    spans = _group_contiguous(selected)
    span_by_start = {s: e for s, e in spans}
    new_items = []
    i = 0
    n = len(items)
    while i < n:
        if i in span_by_start:
            end = span_by_start[i]
            span_label = str(i) if i == end else f"{i}:{end}"
            note_text = f"[pruned items {span_label}: {clean_summary} — full history in memory.db]"
            new_items.append(HarnessNote(id=f"h_{uuid.uuid4().hex[:8]}", content=note_text))
            i = end + 1
        else:
            new_items.append(items[i])
            i += 1

    # Validate final serialized output through the canonical transcript parser before returning.
    raw_bytes = json.dumps({"items": [it.to_dict() for it in new_items]}, ensure_ascii=False).encode("utf-8")
    parse_transcript(raw_bytes)

    chars_after = sum(_item_chars(it) for it in new_items)
    return PrunePlan(
        selected_indices=tuple(selected),
        mode="range_collapse",
        new_items=tuple(new_items),
        items_before=len(items),
        items_after=len(new_items),
        chars_before=chars_before,
        chars_after=chars_after,
        dropped_attachments=dropped_attachments,
    )


def _format_item_full(idx: int, item: TranscriptItem, *, max_chars: int) -> str:
    def _clip(text: str) -> str:
        if max_chars > 0 and len(text) > max_chars:
            return text[:max_chars] + f"\n…[{len(text) - max_chars} chars truncated]"
        return text

    match item:
        case UserItem(id=iid, content=content):
            return f"[{idx}] user (id={iid})\n{_clip(content)}"
        case AssistantItem(id=iid, content=content, tool_calls=calls):
            lines = [f"[{idx}] assistant (id={iid})"]
            if content:
                lines.append(_clip(content))
            for tc in calls:
                lines.append(f"  tool_call id={tc.id} ({tc.description}) $ {tc.command}")
            return "\n".join(lines)
        case ToolResultItem(id=iid, call_id=cid, command=cmd, exit_code=rc, output=out, output_path=op):
            head = f"[{idx}] tool (id={iid}, call_id={cid}, exit={rc})"
            if cmd:
                head += f" $ {cmd}"
            if op:
                head += f"\n  output_path: {op}"
            return f"{head}\n{_clip(out)}"
        case HarnessNote(id=iid, content=content):
            return f"[{idx}] harness (id={iid})\n{_clip(content)}"
        case CustomItem(role=role, data=data):
            return f"[{idx}] {role}\n{_clip(json.dumps(dict(data), ensure_ascii=False))}"
        case _ as unreachable:
            assert_never(unreachable)


def _non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {val}")
    return val


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ctx",
        description="Inspect and safely prune btr's active transcript.json.",
    )
    p.add_argument("--transcript", default=None, help="Path to transcript.json (default: $BTR_TRANSCRIPT)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_stats = sub.add_parser("stats", help="Show per-item size, estimated tokens, % share, and 1-line preview")
    p_stats.add_argument("--json", action="store_true", help="Emit compact JSON output")
    p_stats.add_argument("--transcript", default=argparse.SUPPRESS, help="Path to transcript.json")

    p_show = sub.add_parser("show", help="Inspect specific transcript item(s) by inclusive 0-based index/range")
    p_show.add_argument("spec", help="Index or inclusive range spec (e.g. 4, 3:8, 3-8, 1,4:6)")
    p_show.add_argument(
        "--max-chars",
        type=_non_negative_int,
        default=2000,
        help="Max chars per displayed item body (0 = unlimited, default: 2000)",
    )
    p_show.add_argument("--json", action="store_true", help="Emit compact JSON output")
    p_show.add_argument("--transcript", default=argparse.SUPPRESS, help="Path to transcript.json")

    p_prune = sub.add_parser("prune", help="Safely prune bloated tool outputs or turn ranges from transcript.json")
    p_prune.add_argument("spec", help="Index or inclusive range spec (e.g. 4, 3:8, 4,7)")
    p_prune.add_argument("--summary", required=True, help="Concise summary replacing the pruned content")
    p_prune.add_argument("--dry-run", action="store_true", help="Preview savings without writing transcript.json")
    p_prune.add_argument("--json", action="store_true", help="Emit compact JSON output")
    p_prune.add_argument("--transcript", default=argparse.SUPPRESS, help="Path to transcript.json")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        path = _resolve_transcript_path(args.transcript)
        items = parse_transcript(path.read_bytes())

        match args.cmd:
            case "stats":
                stats, total_chars, total_tokens = compute_stats(items)
                if args.json:
                    payload = {
                        "transcript": str(path),
                        "item_count": len(items),
                        "total_chars": total_chars,
                        "est_tokens": total_tokens,
                        "items": [
                            {
                                "idx": s.index,
                                "role": s.role,
                                "id": s.item_id,
                                "chars": s.chars,
                                "est_tokens": s.est_tokens,
                                "pct": s.pct,
                                "preview": s.preview,
                            }
                            for s in stats
                        ],
                    }
                    print(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
                else:
                    print(f"Transcript: {path}")
                    if not stats:
                        print("(empty transcript)")
                    else:
                        print(f"{'IDX':>3}  {'ROLE':<10}  {'CHARS':>7}  {'~TOK':>6}  {'%':>5}  PREVIEW")
                        for s in stats:
                            print(f"{s.index:>3}  {s.role:<10}  {s.chars:>7}  {s.est_tokens:>6}  {s.pct:>5.1f}  {s.preview}")
                    print(f"Total: {len(items)} item(s) | {total_chars:,} chars | ~{total_tokens:,} tokens")

            case "show":
                indices = parse_index_spec(args.spec, len(items))
                if args.json:
                    payload = {
                        "transcript": str(path),
                        "items": [{"idx": idx, **items[idx].to_dict()} for idx in indices],
                    }
                    print(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
                else:
                    blocks = [_format_item_full(idx, items[idx], max_chars=args.max_chars) for idx in indices]
                    print("\n\n".join(blocks))

            case "prune":
                indices = parse_index_spec(args.spec, len(items))
                plan = plan_prune(items, indices, summary=args.summary)
                if not args.dry_run:
                    write_json_atomic(path, {"items": [it.to_dict() for it in plan.new_items]})
                saved_chars = plan.chars_before - plan.chars_after
                saved_pct = (saved_chars / plan.chars_before * 100.0) if plan.chars_before > 0 else 0.0
                if args.json:
                    payload = {
                        "transcript": str(path),
                        "dry_run": bool(args.dry_run),
                        "mode": plan.mode,
                        "selected_indices": list(plan.selected_indices),
                        "items_before": plan.items_before,
                        "items_after": plan.items_after,
                        "chars_before": plan.chars_before,
                        "chars_after": plan.chars_after,
                        "saved_chars": saved_chars,
                        "saved_pct": round(saved_pct, 1),
                        "dropped_attachments": plan.dropped_attachments,
                    }
                    print(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
                else:
                    prefix = "[dry-run] Would prune" if args.dry_run else "Pruned"
                    att_note = (
                        f", stripped {plan.dropped_attachments} attachment(s)"
                        if plan.dropped_attachments > 0
                        else ""
                    )
                    print(
                        f"{prefix} {len(plan.selected_indices)} item(s) ({plan.mode}): "
                        f"{plan.items_before} -> {plan.items_after} items, "
                        f"{plan.chars_before:,} -> {plan.chars_after:,} chars ({saved_pct:+.1f}% saved{att_note})"
                    )
        return 0
    except (FileNotFoundError, TranscriptValidationError, ValueError, OSError) as exc:
        print(f"ctx: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
