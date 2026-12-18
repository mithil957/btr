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


def dumps_json(data: Any) -> str:
    """Serialize *data* to pretty-printed JSON, base64-encoding SQLite BLOB values."""
    return json.dumps(data, indent=2, ensure_ascii=False, default=_json_default)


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
