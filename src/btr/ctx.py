"""Built-in `ctx` CLI for inspecting and safely pruning `btr`'s editable `transcript.json`."""
from __future__ import annotations

import collections
import json
import os
import re
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, assert_never

import cyclopts
from cyclopts import Parameter, validators

from .cli_schemas import run_cli_app
from .config import write_json_atomic
from .transcript import TranscriptValidationError, parse_transcript
from .types import AssistantItem, CustomItem, HarnessNote, ToolResultItem, TranscriptItem, UserItem

__all__ = ["ItemStat", "PrunePlan", "build_parser", "compute_stats", "main", "parse_index_spec", "plan_prune"]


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
    mode: str
    new_items: tuple[TranscriptItem, ...]
    items_before: int
    items_after: int
    chars_before: int
    chars_after: int
    dropped_attachments: int = 0


def _resolve_transcript_path(explicit: str | None) -> Path:
    raw = explicit if explicit is not None else os.environ.get("BTR_TRANSCRIPT")
    if not raw or not raw.strip():
        raise FileNotFoundError("transcript path not specified (pass `--transcript <path>` or run inside a `btr` session with `$BTR_TRANSCRIPT`)")
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"transcript.json not found at {path}")
    return path


def _item_id_and_preview(item: TranscriptItem) -> tuple[str, str]:
    match item:
        case UserItem(id=iid, content=content) | HarnessNote(id=iid, content=content):
            return iid, content
        case AssistantItem(id=iid, content=content, tool_calls=calls):
            parts = [*([content.strip()] if content.strip() else [])]
            if calls:
                descs = ", ".join(tc.description or tc.command for tc in calls[:3])
                parts.append(f"[{len(calls)} tool_call(s): {descs}{f' (+{len(calls) - 3} more)' if len(calls) > 3 else ''}]")
            return iid, " ".join(parts)
        case ToolResultItem(id=iid, call_id=cid, command=cmd, exit_code=rc, output=out):
            first = out.strip().splitlines()[0] if out.strip() else ""
            head = f"call={cid} exit={rc}" + (f" $ {cmd}" if cmd else "")
            return iid, f"{head} | {first}" if first else head
        case CustomItem(role=role, data=data):
            content = data.get("content")
            return str(data.get("id") or "") or role, (content if isinstance(content, str) else json.dumps(dict(data), ensure_ascii=False))
        case _ as unreachable:
            assert_never(unreachable)


def _collapse_ws(text: str, limit: int = 80) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= limit else flat[: max(1, limit - 1)] + "…"


def _item_chars(item: TranscriptItem) -> int:
    return len(json.dumps(item.to_dict(), ensure_ascii=False, separators=(",", ":")))


def compute_stats(items: Sequence[TranscriptItem]) -> tuple[list[ItemStat], int, int]:
    sizes = [_item_chars(it) for it in items]
    total_chars = sum(sizes)
    stats = [
        ItemStat(
            index=idx, role=item.role, item_id=iid, chars=ch,
            est_tokens=max(1, ch // 4) if ch > 0 else 0,
            pct=round((ch / total_chars * 100.0) if total_chars > 0 else 0.0, 1),
            preview=_collapse_ws(raw_prev, limit=76),
        )
        for idx, (item, ch) in enumerate(zip(items, sizes, strict=True))
        for iid, raw_prev in (_item_id_and_preview(item),)
    ]
    return stats, total_chars, max(1, total_chars // 4) if total_chars > 0 else 0


def parse_index_spec(spec: str, length: int) -> list[int]:
    if not spec.strip():
        raise ValueError("index spec cannot be empty")
    if length <= 0:
        raise ValueError("transcript has no items")
    chosen: set[int] = set()
    for part in spec.strip().split(","):
        if not (tok := part.strip()):
            continue
        sep = ":" if ":" in tok else ("-" if "-" in tok and not tok.startswith("-") else None)
        if sep is not None:
            left_s, right_s = (s.strip() for s in tok.split(sep, 1))
            try:
                start, end = (int(left_s) if left_s else 0), (int(right_s) if right_s else length - 1)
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
            if not (0 <= idx < length):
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
    return [*spans, (start, prev)]


def plan_prune(items: Sequence[TranscriptItem], indices: Sequence[int], *, summary: str) -> PrunePlan:
    clean_summary = summary.strip()
    if not clean_summary:
        raise ValueError("--summary cannot be empty")
    selected = sorted(set(indices))
    if not selected:
        raise ValueError("no items selected to prune")
    selected_set = set(selected)
    chars_before = sum(_item_chars(it) for it in items)

    if all(isinstance(items[i], ToolResultItem) for i in selected):
        new_items: list[TranscriptItem] = []
        dropped = 0
        for idx, item in enumerate(items):
            if idx in selected_set and isinstance(item, ToolResultItem):
                dropped += len(item.attachments)
                where = f"{item.output_path} / memory.db" if item.output_path else "memory.db"
                new_items.append(ToolResultItem(id=item.id, call_id=item.call_id, command=item.command, exit_code=item.exit_code, output=f"[pruned: {clean_summary} — full output in {where}]", output_path=item.output_path))
            else:
                new_items.append(item)
        return PrunePlan(selected_indices=tuple(selected), mode="tool_output", new_items=tuple(new_items), items_before=len(items), items_after=len(new_items), chars_before=chars_before, chars_after=sum(_item_chars(it) for it in new_items), dropped_attachments=dropped)

    open_calls: dict[str, collections.deque[int]] = collections.defaultdict(collections.deque)
    for idx, item in enumerate(items):
        if isinstance(item, AssistantItem):
            for tc in item.tool_calls:
                if tc.id:
                    open_calls[tc.id].append(idx)
        elif isinstance(item, ToolResultItem) and item.call_id and (q := open_calls.get(item.call_id)):
            a_idx = q.popleft()
            if (a_idx in selected_set) != (idx in selected_set):
                if a_idx in selected_set:
                    raise ValueError(f"refusing to split tool_call/tool_result pair {item.call_id!r}: assistant item[{a_idx}] is selected but tool result item [{idx}] remains outside selection (include it in the range)")
                raise ValueError(f"refusing to split tool_call/tool_result pair {item.call_id!r}: tool result item [{idx}] is selected but assistant item[{a_idx}] remains outside selection (either include the assistant item or prune only the tool result item(s))")

    dropped = sum(len(it.attachments) for i in selected if isinstance((it := items[i]), ToolResultItem))
    span_by_start = dict(_group_contiguous(selected))
    new_items = []
    i = 0
    while i < len(items):
        if (end := span_by_start.get(i)) is not None:
            label = str(i) if i == end else f"{i}:{end}"
            new_items.append(HarnessNote(id=f"h_{uuid.uuid4().hex[:8]}", content=f"[pruned items {label}: {clean_summary} — full history in memory.db]"))
            i = end + 1
        else:
            new_items.append(items[i])
            i += 1
    parse_transcript(json.dumps({"items": [it.to_dict() for it in new_items]}, ensure_ascii=False).encode("utf-8"))
    return PrunePlan(selected_indices=tuple(selected), mode="range_collapse", new_items=tuple(new_items), items_before=len(items), items_after=len(new_items), chars_before=chars_before, chars_after=sum(_item_chars(it) for it in new_items), dropped_attachments=dropped)


def _format_item_full(idx: int, item: TranscriptItem, *, max_chars: int) -> str:
    clip = lambda t: (t[:max_chars] + f"\n…[{len(t) - max_chars} chars truncated]") if (max_chars > 0 and len(t) > max_chars) else t  # noqa: E731
    match item:
        case UserItem(id=iid, content=content):
            return f"[{idx}] user (id={iid})\n{clip(content)}"
        case AssistantItem(id=iid, content=content, tool_calls=calls):
            return "\n".join([f"[{idx}] assistant (id={iid})", *([clip(content)] if content else []), *(f"  tool_call id={tc.id} ({tc.description}) $ {tc.command}" for tc in calls)])
        case ToolResultItem(id=iid, call_id=cid, command=cmd, exit_code=rc, output=out, output_path=op):
            head = f"[{idx}] tool (id={iid}, call_id={cid}, exit={rc})" + (f" $ {cmd}" if cmd else "") + (f"\n  output_path: {op}" if op else "")
            return f"{head}\n{clip(out)}"
        case HarnessNote(id=iid, content=content):
            return f"[{idx}] harness (id={iid})\n{clip(content)}"
        case CustomItem(role=role, data=data):
            return f"[{idx}] {role}\n{clip(json.dumps(dict(data), ensure_ascii=False))}"
        case _ as unreachable:
            assert_never(unreachable)


def build_parser() -> cyclopts.App:
    app = cyclopts.App(name="ctx", help="Inspect and safely prune btr's active transcript.json.", help_format="plaintext")

    @app.command
    def stats(*, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, transcript: str | None = None) -> int:
        path = _resolve_transcript_path(transcript)
        items = parse_transcript(path.read_bytes())
        rows, total_chars, total_tokens = compute_stats(items)
        if as_json:
            print(json.dumps({"transcript": str(path), "item_count": len(items), "total_chars": total_chars, "est_tokens": total_tokens, "items": [{"idx": s.index, "role": s.role, "id": s.item_id, "chars": s.chars, "est_tokens": s.est_tokens, "pct": s.pct, "preview": s.preview} for s in rows]}, separators=(",", ":"), ensure_ascii=False))
        else:
            print(f"Transcript: {path}")
            if not rows:
                print("(empty transcript)")
            else:
                print(f"{'IDX':>3}  {'ROLE':<10}  {'CHARS':>7}  {'~TOK':>6}  {'%':>5}  PREVIEW")
                for s in rows:
                    print(f"{s.index:>3}  {s.role:<10}  {s.chars:>7}  {s.est_tokens:>6}  {s.pct:>5.1f}  {s.preview}")
            print(f"Total: {len(items)} item(s) | {total_chars:,} chars | ~{total_tokens:,} tokens")
        return 0

    @app.command
    def show(spec: str, *, max_chars: Annotated[int, Parameter(name="--max-chars", validator=validators.Number(gte=0))] = 2000, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, transcript: str | None = None) -> int:
        path = _resolve_transcript_path(transcript)
        items = parse_transcript(path.read_bytes())
        indices = parse_index_spec(spec, len(items))
        if as_json:
            print(json.dumps({"transcript": str(path), "items": [{"idx": idx, **items[idx].to_dict()} for idx in indices]}, separators=(",", ":"), ensure_ascii=False))
        else:
            print("\n\n".join(_format_item_full(idx, items[idx], max_chars=max_chars) for idx in indices))
        return 0

    @app.command
    def prune(spec: str, *, summary: str, dry_run: Annotated[bool, Parameter(name="--dry-run", negative="")] = False, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, transcript: str | None = None) -> int:
        path = _resolve_transcript_path(transcript)
        items = parse_transcript(path.read_bytes())
        plan = plan_prune(items, parse_index_spec(spec, len(items)), summary=summary)
        if not dry_run:
            write_json_atomic(path, {"items": [it.to_dict() for it in plan.new_items]})
        saved = plan.chars_before - plan.chars_after
        pct = (saved / plan.chars_before * 100.0) if plan.chars_before > 0 else 0.0
        if as_json:
            print(json.dumps({"transcript": str(path), "dry_run": dry_run, "mode": plan.mode, "selected_indices": list(plan.selected_indices), "items_before": plan.items_before, "items_after": plan.items_after, "chars_before": plan.chars_before, "chars_after": plan.chars_after, "saved_chars": saved, "saved_pct": round(pct, 1), "dropped_attachments": plan.dropped_attachments}, separators=(",", ":"), ensure_ascii=False))
        else:
            att = f", stripped {plan.dropped_attachments} attachment(s)" if plan.dropped_attachments > 0 else ""
            print(f"{'[dry-run] Would prune' if dry_run else 'Pruned'} {len(plan.selected_indices)} item(s) ({plan.mode}): {plan.items_before} -> {plan.items_after} items, {plan.chars_before:,} -> {plan.chars_after:,} chars ({pct:+.1f}% saved{att})")
        return 0

    return app


def main(argv: list[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if len(tokens) >= 2 and tokens[0] == "--transcript":
        tokens = [*tokens[2:], tokens[0], tokens[1]]
    elif tokens and tokens[0].startswith("--transcript="):
        tokens = [*tokens[1:], tokens[0]]
    try:
        return run_cli_app(build_parser(), tokens, prog="ctx")
    except (FileNotFoundError, TranscriptValidationError, ValueError, OSError) as exc:
        print(f"ctx: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
