"""Session fork/merge lineage DAG queries and ASCII tree rendering."""
from __future__ import annotations

import collections
import json
from collections.abc import Callable, Sequence
from typing import Any

from ..render import sanitize_terminal_text

__all__ = ["build_session_tree", "format_session_tree"]

_MAX_ANCESTOR_HOPS = 64
type RowFetcher = Callable[[str, Sequence[Any]], Sequence[Any]]


def _parse_json_obj(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _row_to_node(row: Any) -> dict[str, Any]:
    meta = _parse_json_obj(row["meta_json"])
    raw_merged = meta.get("merged_branches")
    merged_branches = (
        {
            bid: {"mode": str(info.get("mode") or "squash"), "merged_items": int(info.get("merged_items") or 0), "merged_at": str(info.get("merged_at") or "")}
            for bid, info in raw_merged.items()
            if isinstance(bid, str) and bid and isinstance(info, dict)
        }
        if isinstance(raw_merged, dict)
        else {}
    )
    raw_fi, raw_t = meta.get("fork_item_index"), meta.get("turn")
    return {
        "session_id": str(row["session_id"]), "source": str(row["source"]), "cwd": str(row["cwd"] or ""),
        "title": str(row["title"] or ""), "model": str(row["model"] or ""), "parent_id": str(row["parent_id"] or ""),
        "started_at": str(row["started_at"] or ""), "updated_at": str(row["updated_at"] or ""),
        "fork_item_index": raw_fi if isinstance(raw_fi, int) and not isinstance(raw_fi, bool) and raw_fi >= 0 else None,
        "cache_origin_session_id": str(meta.get("cache_origin_session_id") or ""),
        "turn": raw_t if isinstance(raw_t, int) and not isinstance(raw_t, bool) and raw_t >= 0 else None,
        "worktree_path": str(meta.get("worktree_path") or ""), "git_branch": str(meta.get("git_branch") or ""),
        "merged_branches": merged_branches, "merged_into": [],
    }


def _attach_merge_edges(fetch_rows: RowFetcher, nodes: dict[str, dict[str, Any]], *, source: str) -> None:
    for tid, tnode in nodes.items():
        for bid, info in (tnode.get("merged_branches") or {}).items():
            if (bnode := nodes.get(bid)) is not None:
                bnode["merged_into"].append({"target_id": tid, "mode": str(info.get("mode") or "squash"), "merged_items": int(info.get("merged_items") or 0), "merged_at": str(info.get("merged_at") or "")})
    if not nodes:
        return
    sids = tuple(nodes)
    try:
        ev_rows = fetch_rows(
            f"SELECT session_id, ts, payload_json FROM events WHERE source = ? AND event_type = 'session_merge' AND session_id IN ({','.join('?' for _ in sids)}) ORDER BY id ASC",
            (source, *sids),
        )
    except Exception:
        return
    for row in ev_rows:
        try:
            payload, row_ts, row_sid = _parse_json_obj(row["payload_json"]), str(row["ts"] or ""), str(row["session_id"] or "")
        except (KeyError, IndexError, TypeError):
            continue
        if not payload:
            continue
        tid = str(payload.get("target_session_id") or row_sid).strip()
        mode = str(payload.get("mode") or ("git-only" if payload.get("git_only") else "squash"))
        m_items = int(payload.get("merged_items") or 0)
        bids = [b for b in [str(payload.get("branch_session_id") or "").strip()] if b]
        if isinstance(many := payload.get("branch_session_ids"), list):
            bids.extend(b.strip() for b in many if isinstance(b, str) and b.strip())
        for bid in bids:
            if tid and (bnode := nodes.get(bid)) is not None and not any(str(e.get("target_id") or "") == tid for e in bnode["merged_into"]):
                bnode["merged_into"].append({"target_id": tid, "mode": mode, "merged_items": m_items, "merged_at": row_ts})


def build_session_tree(fetch_rows: RowFetcher, *, session_id: str | None = None, source: str = "btr", limit: int = 200) -> dict[str, Any]:
    lim = max(1, int(limit))
    cols = "source, session_id, cwd, title, model, parent_id, started_at, updated_at, meta_json"
    nodes: dict[str, dict[str, Any]] = {}
    truncated = False

    if session_id:
        rows = fetch_rows(f"SELECT {cols} FROM sessions WHERE source = ? AND session_id = ? LIMIT 1", (source, session_id))
        if not rows:
            return {"focus_session_id": session_id, "roots": [], "nodes": {}, "children": {}, "total_nodes": 0, "truncated": False}
        cur = _row_to_node(rows[0])
        root_id = cur["session_id"]
        nodes[root_id] = cur
        visited_up, hops = {root_id}, 0
        while cur["parent_id"] and hops < _MAX_ANCESTOR_HOPS and cur["parent_id"] not in visited_up:
            p_rows = fetch_rows(f"SELECT {cols} FROM sessions WHERE source = ? AND session_id = ? LIMIT 1", (source, cur["parent_id"]))
            if not p_rows:
                break
            cur = _row_to_node(p_rows[0])
            root_id = cur["session_id"]
            nodes[root_id] = cur
            visited_up.add(root_id)
            hops += 1
        queue, expanded = collections.deque([root_id]), set()
        while queue and not truncated:
            psid = queue.popleft()
            if psid in expanded:
                continue
            expanded.add(psid)
            for cr in fetch_rows(f"SELECT {cols} FROM sessions WHERE source = ? AND parent_id = ? ORDER BY started_at ASC, updated_at ASC, session_id ASC", (source, psid)):
                cn = _row_to_node(cr)
                cid = cn["session_id"]
                if cid not in nodes:
                    if len(nodes) >= lim:
                        truncated = True
                        break
                    nodes[cid] = cn
                if cid not in expanded:
                    queue.append(cid)
    else:
        raw_rows = fetch_rows(f"SELECT {cols} FROM sessions WHERE source = ? ORDER BY updated_at DESC LIMIT ?", (source, lim + 1))
        truncated = len(raw_rows) > lim
        for r in raw_rows[:lim]:
            n = _row_to_node(r)
            nodes[n["session_id"]] = n

    _attach_merge_edges(fetch_rows, nodes, source=source)
    children_map: dict[str, list[str]] = {sid: [] for sid in nodes}
    roots: list[str] = []
    for sid, node in nodes.items():
        if (pid := node["parent_id"]) and pid in nodes and pid != sid:
            children_map[pid].append(sid)
        else:
            roots.append(sid)

    chron = lambda sid: (str(nodes[sid].get("started_at") or ""), str(nodes[sid].get("updated_at") or ""), sid)  # noqa: E731
    for cl in children_map.values():
        cl.sort(key=chron)
    if session_id:
        roots.sort(key=chron)
    else:
        roots.sort(key=lambda sid: (str(nodes[sid].get("updated_at") or ""), sid), reverse=True)
    return {"focus_session_id": session_id or "", "roots": roots, "nodes": nodes, "children": children_map, "total_nodes": len(nodes), "truncated": truncated}


def _short_id(sid: str) -> str:
    return sid if len(sid) <= 22 else f"{sid[:12]}..{sid[-6:]}"


def _format_node_line(node: dict[str, Any], *, is_current: bool, sanitize: bool) -> str:
    clean = sanitize_terminal_text if sanitize else (lambda s: s)
    title = clean(str(node.get("title") or "(untitled)"))
    title = title if len(title) <= 48 else title[:45] + "..."
    tags = [
        *([f"fork@{node['fork_item_index']}"] if isinstance(node.get("fork_item_index"), int) else []),
        *(["cache"] if node.get("cache_origin_session_id") else []),
        *([f"wt:{clean(str(node['git_branch']))}"] if node.get("git_branch") else (["wt"] if node.get("worktree_path") else [])),
    ]
    bits = ["(current)"] if is_current else []
    pid = str(node.get("parent_id") or "")
    if merged := (node.get("merged_into") or []):
        bits.append(", ".join(
            f"✓ merged ({clean(str(e.get('mode') or 'squash'))})" if str(e.get("target_id") or "") == pid
            else f"✓ merged -> {clean(_short_id(str(e.get('target_id') or '')))} ({clean(str(e.get('mode') or 'squash'))})"
            for e in merged
        ))
    elif pid:
        bits.append("(unmerged)")
    tag_s = f"  [{', '.join(tags)}]" if tags else ""
    st_s = f"  {' '.join(bits)}" if bits else ""
    return f"{'●' if is_current else '○'} {clean(str(node['session_id']))}  {title!r}{tag_s}{st_s}"


def format_session_tree(tree: dict[str, Any], *, current_session_id: str | None = None, sanitize: bool = True) -> str:
    roots, nodes, children_map = list(tree.get("roots") or ()), dict(tree.get("nodes") or {}), dict(tree.get("children") or {})
    focus = current_session_id or str(tree.get("focus_session_id") or "")
    if not roots or not nodes:
        return "(no sessions in lineage tree)"
    lines: list[str] = []
    visited: set[str] = set()

    def _visit(sid: str, prefix: str, *, is_root: bool, is_last: bool) -> None:
        if sid in visited or sid not in nodes:
            return
        visited.add(sid)
        label = _format_node_line(nodes[sid], is_current=(sid == focus), sanitize=sanitize)
        lines.append(label if is_root else f"{prefix}{'└── ' if is_last else '├── '}{label}")
        child_prefix = "" if is_root else prefix + ("    " if is_last else "│   ")
        kids = [k for k in children_map.get(sid, ()) if k not in visited]
        for idx, kid in enumerate(kids):
            _visit(kid, child_prefix, is_root=False, is_last=(idx == len(kids) - 1))

    for r_idx, rid in enumerate(roots):
        if r_idx > 0:
            lines.append("")
        _visit(rid, "", is_root=True, is_last=True)
    if tree.get("truncated"):
        lines.append(f"\n(tree truncated at {tree.get('total_nodes', len(nodes))} sessions)")
    return "\n".join(lines)
