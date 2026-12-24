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
    dreams_total = int(info.get("dreams_count", 0))
    dreams_active = int(info.get("dreams_active_count", 0))
    dreams_bit = f" | Dreams: {dreams_total} ({dreams_active} active)" if "dreams_count" in info else ""
    lines = [
        f"Database: {info['db_path']}",
        f"Sessions: {info['sessions_count']} | Events: {info['events_count']}{dreams_bit}"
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
    if "dream_types" in info:
        lines.append("")
        lines.append("Dreams by status/kind:")
        dream_types = info["dream_types"]
        if not dream_types:
            lines.append("  (none yet)")
        else:
            for dg in dream_types:
                keys = ", ".join(dg["payload_keys"]) if dg["payload_keys"] else "(empty)"
                lines.append(
                    f"  - {dg['status']} / {dg['kind']}: {dg['dream_count']} dream(s) | payload_json keys: {keys}"
                )
    lines.append("")
    lines.append("Example commands:")
    for ex in info["examples"]:
        lines.append(f"  {ex}")
    return "\n".join(lines)


def format_search(res: dict[str, Any]) -> str:
    hits = res["hits"]
    layer = res.get("layer")
    layer_note = f", in: {layer}" if layer else ""
    header = f"Matches: {len(hits)} (query: {res['used_query']}{layer_note})"
    if not hits:
        return header
    lines = [header]
    for h in hits:
        snippet = re.sub(r"\s+", " ", (h.get("snippet") or "")).strip()
        if h.get("layer") == "dream":
            scope_bit = f", scope={h['scope']}" if h.get("scope") else ""
            title_bit = f" | {h['title']}" if h.get("title") else ""
            lines.append(
                f"- [dream:{h['kind']}] {h['id']} ({h['status']}, {h['updated_at']}{scope_bit}{title_bit})"
            )
            if snippet:
                lines.append(f"    {snippet}")
        else:
            title = f" | {h['title']}" if h.get("title") else ""
            lines.append(
                f"- [raw:{h['source']}] {h['session_id']} seq={h['seq']} ({h['event_type']}, {h['ts']}{title})"
            )
            lines.append(f"    {snippet}")
    return "\n".join(lines)


def format_dream_list(res: dict[str, Any]) -> str:
    """Format `mem dream` listing read-only."""
    dreams = res["dreams"]
    header = f"Dreams: {len(dreams)}" + (" (truncated; pass --limit 0 for all)" if res.get("truncated") else "")
    if not dreams:
        return header
    lines = [header]
    for d in dreams:
        scope_bit = f" scope={d['scope']}" if d.get("scope") else " scope=global"
        title_bit = f" | {d['title']}" if d.get("title") else ""
        meta_bits: list[str] = []
        if d.get("tags"):
            meta_bits.append("tags=" + ",".join(d["tags"]))
        if d.get("links_count"):
            meta_bits.append(f"links={d['links_count']}")
        if d.get("evidence_count"):
            meta_bits.append(f"evidence={d['evidence_count']}")
        if d.get("artifact_path"):
            meta_bits.append(f"artifact={d['artifact_path']}")
        meta_str = f"  [{', '.join(meta_bits)}]" if meta_bits else ""
        lines.append(
            f"- [{d['kind']}] {d['id']} ({d['status']}, {d['updated_at']},{scope_bit}){title_bit}{meta_str}"
        )
        if d.get("content_preview"):
            lines.append(f"    {d['content_preview']}")
    return "\n".join(lines)


def format_dream_detail(dream: dict[str, Any]) -> str:
    """Format `mem dream <id>` full detail view including parsed links, backlinks, evidence, and artifact."""
    title = dream.get("title") or "(untitled)"
    lines = [
        f"Dream: {dream['id']} [{dream['kind']}] ({dream['status']}) | {title}",
        f"  scope: {dream['scope'] or '(global)'} | dream_id: {dream['dream_id'] or '(none)'} "
        f"| created: {dream['created_at']} | updated: {dream['updated_at']}",
    ]
    tags = dream.get("tags") or []
    if tags:
        lines.append("  tags: " + ", ".join(str(t) for t in tags))
    artifact = dream.get("artifact")
    if isinstance(artifact, dict) and artifact:
        parts = [f"{k}={v}" for k, v in artifact.items()]
        lines.append("  artifact: " + " | ".join(parts))

    content = (dream.get("content") or "").strip()
    if content:
        lines.append("")
        lines.append(content)

    links = dream.get("links") or []
    if links:
        lines.append("")
        lines.append("Outbound links:")
        for lnk in links:
            if isinstance(lnk, dict):
                rel = lnk.get("rel", "relates_to")
                to = lnk.get("to", "")
                note = f" — {lnk['note']}" if lnk.get("note") else ""
                lines.append(f"  - {rel} -> {to}{note}")
            else:
                lines.append(f"  - {lnk}")

    inbound = dream.get("inbound_links") or []
    if inbound:
        lines.append("")
        lines.append("Inbound links:")
        for lnk in inbound:
            note = f" — {lnk['note']}" if lnk.get("note") else ""
            lines.append(
                f"  - {lnk['from']} [{lnk['kind']}, {lnk['status']}] --{lnk['rel']}--> {dream['id']}{note}"
            )

    evidence = dream.get("evidence") or []
    if evidence:
        lines.append("")
        lines.append("Evidence:")
        for ev in evidence:
            if isinstance(ev, dict):
                src = ev.get("source", "")
                sid = ev.get("session_id", "")
                seq = ev.get("seq")
                seq_str = f" seq={seq}" if seq is not None else ""
                excerpt = f" | {ev['excerpt']}" if ev.get("excerpt") else ""
                lines.append(f"  - [{src}] {sid}{seq_str}{excerpt}")
            else:
                lines.append(f"  - {ev}")

    extra = dream.get("extra_payload") or {}
    if extra:
        lines.append("")
        lines.append("Payload:")
        lines.append("  " + dumps_json(extra, pretty=False))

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
