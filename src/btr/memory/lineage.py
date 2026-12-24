"""Session fork/merge lineage DAG queries and ASCII tree rendering."""
from __future__ import annotations

import collections
import json
from collections.abc import Callable, Sequence
from typing import Any

from ..render import sanitize_terminal_text

__all__ = [
    "build_session_tree",
    "format_session_tree",
]

_MAX_ANCESTOR_HOPS = 64

type RowFetcher = Callable[[str, Sequence[Any]], Sequence[Any]]


def _parse_meta_json(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _row_to_node(row: Any) -> dict[str, Any]:
    meta = _parse_meta_json(row["meta_json"])
    raw_merged = meta.get("merged_branches")
    merged_branches: dict[str, dict[str, Any]] = {}
    if isinstance(raw_merged, dict):
        for bid, info in raw_merged.items():
            if isinstance(bid, str) and bid and isinstance(info, dict):
                merged_branches[bid] = {
                    "mode": str(info.get("mode") or "squash"),
                    "merged_items": int(info.get("merged_items") or 0),
                    "merged_at": str(info.get("merged_at") or ""),
                }
    raw_fork_idx = meta.get("fork_item_index")
    fork_item_index = (
        raw_fork_idx
        if isinstance(raw_fork_idx, int) and not isinstance(raw_fork_idx, bool) and raw_fork_idx >= 0
        else None
    )
    raw_turn = meta.get("turn")
    turn = raw_turn if isinstance(raw_turn, int) and not isinstance(raw_turn, bool) and raw_turn >= 0 else None
    return {
        "session_id": str(row["session_id"]),
        "source": str(row["source"]),
        "cwd": str(row["cwd"] or ""),
        "title": str(row["title"] or ""),
        "model": str(row["model"] or ""),
        "parent_id": str(row["parent_id"] or ""),
        "started_at": str(row["started_at"] or ""),
        "updated_at": str(row["updated_at"] or ""),
        "fork_item_index": fork_item_index,
        "cache_origin_session_id": str(meta.get("cache_origin_session_id") or ""),
        "turn": turn,
        "worktree_path": str(meta.get("worktree_path") or ""),
        "git_branch": str(meta.get("git_branch") or ""),
        "merged_branches": merged_branches,
        "merged_into": [],
    }


def _attach_reverse_merge_edges(nodes: dict[str, dict[str, Any]]) -> None:
    for target_id, target_node in nodes.items():
        merged_map = target_node.get("merged_branches")
        if not isinstance(merged_map, dict):
            continue
        for branch_id, info in merged_map.items():
            branch_node = nodes.get(branch_id)
            if branch_node is not None:
                branch_node["merged_into"].append(
                    {
                        "target_id": target_id,
                        "mode": str(info.get("mode") or "squash"),
                        "merged_items": int(info.get("merged_items") or 0),
                        "merged_at": str(info.get("merged_at") or ""),
                    }
                )


def build_session_tree(
    fetch_rows: RowFetcher,
    *,
    session_id: str | None = None,
    source: str = "btr",
    limit: int = 200,
) -> dict[str, Any]:
    """Build a fork/merge lineage tree (or forest when *session_id* is omitted) from `sessions`."""
    lim = max(1, int(limit))
    cols = "source, session_id, cwd, title, model, parent_id, started_at, updated_at, meta_json"
    nodes: dict[str, dict[str, Any]] = {}
    truncated = False

    if session_id:
        rows = fetch_rows(
            f"SELECT {cols} FROM sessions WHERE source = ? AND session_id = ? LIMIT 1",
            (source, session_id),
        )
        if not rows:
            return {
                "focus_session_id": session_id,
                "roots": [],
                "nodes": {},
                "children": {},
                "total_nodes": 0,
                "truncated": False,
            }

        # Walk upward safely to find the lineage root.
        cur_node = _row_to_node(rows[0])
        nodes[cur_node["session_id"]] = cur_node
        root_id = cur_node["session_id"]
        visited_up = {root_id}
        hops = 0
        while cur_node["parent_id"] and hops < _MAX_ANCESTOR_HOPS:
            pid = cur_node["parent_id"]
            if pid in visited_up:
                break
            p_rows = fetch_rows(
                f"SELECT {cols} FROM sessions WHERE source = ? AND session_id = ? LIMIT 1",
                (source, pid),
            )
            if not p_rows:
                break
            p_node = _row_to_node(p_rows[0])
            nodes[p_node["session_id"]] = p_node
            visited_up.add(p_node["session_id"])
            root_id = p_node["session_id"]
            cur_node = p_node
            hops += 1

        # BFS downward from root_id to collect the complete family.
        queue: collections.deque[str] = collections.deque([root_id])
        expanded: set[str] = set()
        while queue:
            parent_sid = queue.popleft()
            if parent_sid in expanded:
                continue
            expanded.add(parent_sid)
            child_rows = fetch_rows(
                f"SELECT {cols} FROM sessions WHERE source = ? AND parent_id = ? "
                "ORDER BY started_at ASC, updated_at ASC, session_id ASC",
                (source, parent_sid),
            )
            for cr in child_rows:
                c_node = _row_to_node(cr)
                cid = c_node["session_id"]
                if cid not in nodes:
                    if len(nodes) >= lim:
                        truncated = True
                        break
                    nodes[cid] = c_node
                if cid not in expanded:
                    queue.append(cid)
            if truncated:
                break
    else:
        raw_rows = fetch_rows(
            f"SELECT {cols} FROM sessions WHERE source = ? ORDER BY updated_at DESC LIMIT ?",
            (source, lim + 1),
        )
        truncated = len(raw_rows) > lim
        for r in raw_rows[:lim]:
            node = _row_to_node(r)
            nodes[node["session_id"]] = node

    _attach_reverse_merge_edges(nodes)

    children_map: dict[str, list[str]] = {sid: [] for sid in nodes}
    roots: list[str] = []
    for sid, node in nodes.items():
        pid = node["parent_id"]
        if pid and pid in nodes and pid != sid:
            children_map[pid].append(sid)
        else:
            roots.append(sid)

    def _chron_key(sid: str) -> tuple[str, str, str]:
        n = nodes[sid]
        return (str(n.get("started_at") or ""), str(n.get("updated_at") or ""), sid)

    for c_list in children_map.values():
        c_list.sort(key=_chron_key)

    # Order roots newest-updated first in forest mode; chronological in focused single-root mode.
    if session_id:
        roots.sort(key=_chron_key)
    else:
        roots.sort(key=lambda sid: (str(nodes[sid].get("updated_at") or ""), sid), reverse=True)

    return {
        "focus_session_id": session_id or "",
        "roots": roots,
        "nodes": nodes,
        "children": children_map,
        "total_nodes": len(nodes),
        "truncated": truncated,
    }


def _short_id(sid: str) -> str:
    return sid if len(sid) <= 22 else f"{sid[:12]}..{sid[-6:]}"


def _format_node_line(
    node: dict[str, Any],
    *,
    is_current: bool,
    sanitize: bool,
) -> str:
    clean = sanitize_terminal_text if sanitize else (lambda s: s)
    sid = clean(str(node["session_id"]))
    title = clean(str(node.get("title") or "(untitled)"))
    if len(title) > 48:
        title = title[:45] + "..."

    tags: list[str] = []
    fork_idx = node.get("fork_item_index")
    if isinstance(fork_idx, int):
        tags.append(f"fork@{fork_idx}")
    if node.get("cache_origin_session_id"):
        tags.append("cache")
    if node.get("git_branch"):
        tags.append(f"wt:{clean(str(node['git_branch']))}")
    elif node.get("worktree_path"):
        tags.append("wt")

    tag_str = f"  [{', '.join(tags)}]" if tags else ""

    status_bits: list[str] = []
    if is_current:
        status_bits.append("(current)")

    merged_into = node.get("merged_into") or []
    parent_id = str(node.get("parent_id") or "")
    if merged_into:
        labels: list[str] = []
        for edge in merged_into:
            tid = str(edge.get("target_id") or "")
            mode = clean(str(edge.get("mode") or "squash"))
            if tid == parent_id:
                labels.append(f"✓ merged ({mode})")
            else:
                labels.append(f"✓ merged -> {clean(_short_id(tid))} ({mode})")
        status_bits.append(", ".join(labels))
    elif parent_id:
        status_bits.append("(unmerged)")

    status_str = f"  {' '.join(status_bits)}" if status_bits else ""
    marker = "●" if is_current else "○"
    return f"{marker} {sid}  {title!r}{tag_str}{status_str}"


def format_session_tree(
    tree: dict[str, Any],
    *,
    current_session_id: str | None = None,
    sanitize: bool = True,
) -> str:
    """Render a `build_session_tree()` result as an ASCII DAG with fork/cache/merge annotations."""
    roots: list[str] = list(tree.get("roots") or [])
    nodes: dict[str, dict[str, Any]] = dict(tree.get("nodes") or {})
    children_map: dict[str, list[str]] = dict(tree.get("children") or {})
    focus = current_session_id or str(tree.get("focus_session_id") or "")

    if not roots or not nodes:
        return "(no sessions in lineage tree)"

    lines: list[str] = []
    visited: set[str] = set()

    def _visit(sid: str, prefix: str, *, is_root: bool, is_last: bool) -> None:
        if sid in visited or sid not in nodes:
            return
        visited.add(sid)
        node = nodes[sid]
        label = _format_node_line(node, is_current=(sid == focus), sanitize=sanitize)
        if is_root:
            lines.append(label)
            child_prefix = ""
        else:
            connector = "└── " if is_last else "├── "
            lines.append(f"{prefix}{connector}{label}")
            child_prefix = prefix + ("    " if is_last else "│   ")
        kids = [k for k in children_map.get(sid, []) if k not in visited]
        for idx, kid in enumerate(kids):
            _visit(kid, child_prefix, is_root=False, is_last=(idx == len(kids) - 1))

    for r_idx, root_id in enumerate(roots):
        if r_idx > 0:
            lines.append("")
        _visit(root_id, "", is_root=True, is_last=True)

    if tree.get("truncated"):
        lines.append(f"\n(tree truncated at {tree.get('total_nodes', len(nodes))} sessions)")
    return "\n".join(lines)
