"""Output formatters and BLOB-safe JSON serialization for `mem` CLI responses."""
from __future__ import annotations

import base64
import json
import re
from typing import Any


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        return f"base64:{base64.b64encode(raw).decode('ascii')}"
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps_json(data: Any, *, pretty: bool = False) -> str:
    """Serialize *data* to JSON (compact single-line by default), base64-encoding SQLite BLOB values."""
    if pretty:
        return json.dumps(data, indent=2, ensure_ascii=False, default=_json_default)
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False, default=_json_default)


def format_describe(info: dict[str, Any]) -> str:
    lines = [
        f"Database: {info['db_path']}",
        f"Sessions: {info['sessions_count']} | Events: {info['events_count']}"
        + (f" | Range: {info['earliest_ts']} .. {info['latest_ts']}" if info["earliest_ts"] else ""),
        "",
        "Tables:",
    ]
    for t in info["tables"]:
        ddl = re.sub(r"\s+", " ", (t["sql"] or "").strip())
        lines.append(f"  - {t['name']} ({t['type']}): {ddl}")
    lines.append("")
    lines.append("Event types by source:")
    if not info["event_types"]:
        lines.append("  (none yet)")
    else:
        for g in info["event_types"]:
            keys = ", ".join(g["payload_keys"]) if g["payload_keys"] else "(empty)"
            lines.append(
                f"  - {g['source']} / {g['event_type']}: {g['event_count']} events "
                f"({g['session_count']} sessions) | payload_json keys: {keys}"
            )
    lines.append("")
    lines.append("Example commands:")
    for ex in info["examples"]:
        lines.append(f"  {ex}")
    return "\n".join(lines)


def format_search(res: dict[str, Any]) -> str:
    hits = res["hits"]
    header = f"Matches: {len(hits)} (query: {res['used_query']})"
    if not hits:
        return header
    lines = [header]
    for h in hits:
        title = f" | {h['title']}" if h["title"] else ""
        snippet = re.sub(r"\s+", " ", (h["snippet"] or "")).strip()
        lines.append(
            f"- [{h['source']}] {h['session_id']} seq={h['seq']} ({h['event_type']}, {h['ts']}{title})"
        )
        lines.append(f"    {snippet}")
    return "\n".join(lines)


def _format_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bytes, bytearray, memoryview)):
        return "0x" + bytes(val).hex()
    return str(val)


def format_jsonl(res: dict[str, Any]) -> str:
    """Format query results as compact JSON Lines (one JSON object per row)."""
    cols = res["columns"]
    rows = res["rows"]
    if not cols or not rows:
        return ""
    lines = [dumps_json(dict(zip(cols, row, strict=False)), pretty=False) for row in rows]
    return "\n".join(lines)


def _escape_tsv_cell(val: Any) -> str:
    return _format_cell(val).replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


def format_tsv(res: dict[str, Any]) -> str:
    """Format query results as tab-separated values with escaped tabs/newlines."""
    cols = res["columns"]
    rows = res["rows"]
    if not cols:
        return ""
    lines = ["\t".join(_escape_tsv_cell(c) for c in cols)]
    lines.extend("\t".join(_escape_tsv_cell(v) for v in row) for row in rows)
    return "\n".join(lines)


def format_session(res: dict[str, Any]) -> str:
    """Format a `mem session <id>` narrative transcript read-only."""
    sess = res["session"]
    events = res["events"]
    title = sess.get("title") or "(untitled)"
    header = f"Session: {sess['session_id']} [{sess['source']}] | {title}"
    meta_bits = [b for b in (sess.get("model"), sess.get("cwd"), sess.get("updated_at")) if b]
    lines = [header]
    if meta_bits:
        lines.append("  " + " | ".join(meta_bits))
    if not events:
        lines.append("(no matching events)")
        return "\n".join(lines)
    lines.append("")
    for ev in events:
        role_part = f"/{ev['role']}" if ev.get("role") and ev["role"] != ev["event_type"] else ""
        ts_part = f" {ev['ts']}" if ev.get("ts") else ""
        lines.append(f"[seq={ev['seq']} {ev['event_type']}{role_part}{ts_part}]")
        content = ev.get("content") or ""
        if content:
            lines.append(content)
    if res.get("truncated"):
        lines.append(f"... ({res['event_count']} event(s) shown, truncated; pass --limit 0 for all)")
    return "\n".join(lines)


def format_table(res: dict[str, Any]) -> str:
    cols = res["columns"]
    rows = res["rows"]
    if not cols:
        return "(no columns returned)"
    str_rows = [[_format_cell(v) for v in r] for r in rows]
    widths = [len(c) for c in cols]
    for r in str_rows:
        for i, v in enumerate(r):
            one_line = v.replace("\n", "\\n")
            widths[i] = min(80, max(widths[i], len(one_line)))

    def fmt_row(vals: list[str]) -> str:
        cells = []
        for i, v in enumerate(vals):
            s = v.replace("\n", "\\n")
            if len(s) > 80:
                s = s[:77] + "..."
            cells.append(s.ljust(widths[i]))
        return " | ".join(cells)

    lines = [fmt_row(cols), "-+-".join("-" * w for w in widths)]
    lines.extend(fmt_row(r) for r in str_rows)
    footer = f"({res['row_count']} row(s)" + (", truncated; pass --limit 0 for all)" if res["truncated"] else ")")
    lines.append(footer)
    return "\n".join(lines)
