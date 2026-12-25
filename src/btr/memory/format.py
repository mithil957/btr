"""Output formatters and BLOB-safe JSON serialization for `mem` CLI responses."""
from __future__ import annotations

import base64
import json
import re
from typing import Any


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return f"base64:{base64.b64encode(bytes(obj)).decode('ascii')}"
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps_json(data: Any, *, pretty: bool = False) -> str:
    if pretty:
        return json.dumps(data, indent=2, ensure_ascii=False, default=_json_default)
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False, default=_json_default)


def format_describe(info: dict[str, Any]) -> str:
    dreams_bit = f" | Dreams: {int(info.get('dreams_count', 0))} ({int(info.get('dreams_active_count', 0))} active)" if "dreams_count" in info else ""
    rng = f" | Range: {info['earliest_ts']} .. {info['latest_ts']}" if info["earliest_ts"] else ""
    lines = [
        f"Database: {info['db_path']}",
        f"Sessions: {info['sessions_count']} | Events: {info['events_count']}{dreams_bit}{rng}",
        "", "Tables:",
        *(f"  - {t['name']} ({t['type']}): {re.sub(r'\\s+', ' ', (t['sql'] or '').strip())}" for t in info["tables"]),
        "", "Event types by source:",
        *([
            f"  - {g['source']} / {g['event_type']}: {g['event_count']} events ({g['session_count']} sessions) | payload_json keys: {', '.join(g['payload_keys']) or '(empty)'}"
            for g in info["event_types"]
        ] or ["  (none yet)"]),
    ]
    if "dream_types" in info:
        lines += ["", "Dreams by status/kind:", *([
            f"  - {dg['status']} / {dg['kind']}: {dg['dream_count']} dream(s) | payload_json keys: {', '.join(dg['payload_keys']) or '(empty)'}"
            for dg in info["dream_types"]
        ] or ["  (none yet)"])]
    lines += ["", "Example commands:", *(f"  {ex}" for ex in info["examples"])]
    return "\n".join(lines)


def format_search(res: dict[str, Any]) -> str:
    hits = res["hits"]
    layer_note = f", in: {res['layer']}" if res.get("layer") else ""
    lines = [f"Matches: {len(hits)} (query: {res['used_query']}{layer_note})"]
    for h in hits:
        snip = re.sub(r"\s+", " ", (h.get("snippet") or "")).strip()
        title = f" | {h['title']}" if h.get("title") else ""
        if h.get("layer") == "dream":
            scope = f", scope={h['scope']}" if h.get("scope") else ""
            lines.append(f"- [dream:{h['kind']}] {h['id']} ({h['status']}, {h['updated_at']}{scope}{title})")
            if snip:
                lines.append(f"    {snip}")
        else:
            lines.append(f"- [raw:{h['source']}] {h['session_id']} seq={h['seq']} ({h['event_type']}, {h['ts']}{title})")
            lines.append(f"    {snip}")
    return "\n".join(lines)


def format_dream_list(res: dict[str, Any]) -> str:
    dreams = res["dreams"]
    lines = [f"Dreams: {len(dreams)}" + (" (truncated; pass --limit 0 for all)" if res.get("truncated") else "")]
    for d in dreams:
        scope = f" scope={d['scope']}" if d.get("scope") else " scope=global"
        title = f" | {d['title']}" if d.get("title") else ""
        bits = [
            *(["tags=" + ",".join(d["tags"])] if d.get("tags") else []),
            *([f"links={d['links_count']}"] if d.get("links_count") else []),
            *([f"evidence={d['evidence_count']}"] if d.get("evidence_count") else []),
            *([f"artifact={d['artifact_path']}"] if d.get("artifact_path") else []),
        ]
        meta = f"  [{', '.join(bits)}]" if bits else ""
        lines.append(f"- [{d['kind']}] {d['id']} ({d['status']}, {d['updated_at']},{scope}){title}{meta}")
        if d.get("content_preview"):
            lines.append(f"    {d['content_preview']}")
    return "\n".join(lines)


def format_dream_detail(dream: dict[str, Any]) -> str:
    lines = [
        f"Dream: {dream['id']} [{dream['kind']}] ({dream['status']}) | {dream.get('title') or '(untitled)'}",
        f"  scope: {dream['scope'] or '(global)'} | dream_id: {dream['dream_id'] or '(none)'} | created: {dream['created_at']} | updated: {dream['updated_at']}",
    ]
    if tags := dream.get("tags"):
        lines.append("  tags: " + ", ".join(str(t) for t in tags))
    if isinstance(art := dream.get("artifact"), dict) and art:
        lines.append("  artifact: " + " | ".join(f"{k}={v}" for k, v in art.items()))
    if content := (dream.get("content") or "").strip():
        lines += ["", content]
    if links := dream.get("links"):
        lines += ["", "Outbound links:"] + [
            (f"  - {lnk.get('rel', 'relates_to')} -> {lnk.get('to', '')}" + (f" — {lnk['note']}" if lnk.get("note") else ""))
            if isinstance(lnk, dict) else f"  - {lnk}"
            for lnk in links
        ]
    if inbound := dream.get("inbound_links"):
        lines += ["", "Inbound links:"] + [
            f"  - {lnk['from']} [{lnk['kind']}, {lnk['status']}] --{lnk['rel']}--> {dream['id']}" + (f" — {lnk['note']}" if lnk.get("note") else "")
            for lnk in inbound
        ]
    if evidence := dream.get("evidence"):
        lines += ["", "Evidence:"] + [
            (
                f"  - [{ev.get('source', '')}] {ev.get('session_id', '')}"
                + (f" seq={ev['seq']}" if ev.get("seq") is not None else "")
                + (f" | {ev['excerpt']}" if ev.get("excerpt") else "")
            )
            if isinstance(ev, dict) else f"  - {ev}"
            for ev in evidence
        ]
    if extra := dream.get("extra_payload"):
        lines += ["", "Payload:", "  " + dumps_json(extra, pretty=False)]
    return "\n".join(lines)


def _format_cell(val: Any) -> str:
    if val is None:
        return ""
    return "0x" + bytes(val).hex() if isinstance(val, (bytes, bytearray, memoryview)) else str(val)


def format_jsonl(res: dict[str, Any]) -> str:
    cols, rows = res["columns"], res["rows"]
    return "\n".join(dumps_json(dict(zip(cols, row, strict=False)), pretty=False) for row in rows) if (cols and rows) else ""


def _esc_tsv(val: Any) -> str:
    return _format_cell(val).replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


def format_tsv(res: dict[str, Any]) -> str:
    cols = res["columns"]
    if not cols:
        return ""
    return "\n".join(["\t".join(_esc_tsv(c) for c in cols), *("\t".join(_esc_tsv(v) for v in row) for row in res["rows"])])


def format_session(res: dict[str, Any]) -> str:
    sess, events = res["session"], res["events"]
    lines = [f"Session: {sess['session_id']} [{sess['source']}] | {sess.get('title') or '(untitled)'}"]
    if meta := [b for b in (sess.get("model"), sess.get("cwd"), sess.get("updated_at")) if b]:
        lines.append("  " + " | ".join(meta))
    if not events:
        return "\n".join([*lines, "(no matching events)"])
    lines.append("")
    for ev in events:
        role = f"/{ev['role']}" if ev.get("role") and ev["role"] != ev["event_type"] else ""
        ts = f" {ev['ts']}" if ev.get("ts") else ""
        lines.append(f"[seq={ev['seq']} {ev['event_type']}{role}{ts}]")
        if ev.get("content"):
            lines.append(ev["content"])
    if res.get("truncated"):
        lines.append(f"... ({res['event_count']} event(s) shown, truncated; pass --limit 0 for all)")
    return "\n".join(lines)


def format_table(res: dict[str, Any]) -> str:
    cols, rows = res["columns"], res["rows"]
    if not cols:
        return "(no columns returned)"
    str_rows = [[_format_cell(v).replace("\n", "\\n") for v in r] for r in rows]
    widths = [min(80, max([len(c), *(len(r[i]) for r in str_rows)])) for i, c in enumerate(cols)]
    fmt = lambda vals: " | ".join((s[:77] + "..." if len(s) > 80 else s).ljust(widths[i]) for i, s in enumerate(vals))  # noqa: E731
    footer = f"({res['row_count']} row(s)" + (", truncated; pass --limit 0 for all)" if res["truncated"] else ")")
    return "\n".join([fmt(cols), "-+-".join("-" * w for w in widths), *(fmt(r) for r in str_rows), footer])
