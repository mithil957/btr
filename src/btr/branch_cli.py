"""CLI subcommands for Git-grade session branching: `btr fork`, `btr diff`, `btr merge`, `btr tree`."""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

from . import session_ops
from .commands import format_branch_diff, format_merge_message
from .config import ensure_home, memory_db_path
from .memory import MemoryReader, format_session_tree
from .session import InvalidSessionIdError, Session, SessionBusy, SessionStore
from .transcript import TranscriptValidationError

__all__ = [
    "cmd_diff",
    "cmd_fork",
    "cmd_merge",
    "cmd_tree",
]


def _resolve_source_session_id(store: SessionStore, explicit: str | None) -> str:
    if explicit:
        return store.resolve(explicit)
    env_sid = (os.environ.get("BTR_SESSION_ID") or "").strip()
    if env_sid:
        return store.resolve(env_sid)
    latest = store.find_latest_for_cwd(Path.cwd())
    if latest:
        return latest
    raise FileNotFoundError(
        "no session specified and no active ($BTR_SESSION_ID) or recent session found for current directory"
    )


def _dump_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def cmd_fork(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr fork [session_id] [--title TITLE] [--no-cache] [--home HOME] [--json]`."""
    p = argparse.ArgumentParser(
        prog="btr fork",
        description=(
            "Fork a btr session into a new independent branch (prefix-cache-preserving by default).\n"
            "Safe to invoke against an active session ($BTR_SESSION_ID) without lock contention."
        ),
    )
    p.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="Parent session ID or prefix (default: $BTR_SESSION_ID or latest session in cwd)",
    )
    p.add_argument("--title", default=None, help="Title for the new forked branch")
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Start the branch with a fresh prompt cache header instead of sharing the parent's KV prefix",
    )
    p.add_argument("--workdir", default=None, help="Optional override working directory for the forked branch")
    p.add_argument("--json", action="store_true", help="Emit JSON result envelope on stdout")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    try:
        home = ensure_home(args.home)
        store = SessionStore(home)
        parent_id = _resolve_source_session_id(store, args.session_id)
        with store.open_readonly(parent_id) as parent_sess, session_ops.fork(
            store,
            parent_sess,
            title=args.title,
            preserve_cache=not args.no_cache,
            workdir=args.workdir,
        ) as forked:
            payload = {
                "session_id": forked.session_id,
                "parent_id": forked.meta.parent_id,
                "title": forked.meta.title,
                "fork_item_index": forked.meta.fork_item_index,
                "cache_shared": bool(forked.meta.cache_origin_session_id),
                "cache_origin_session_id": forked.meta.cache_origin_session_id,
                "workdir": str(forked.workdir),
                "transcript_path": str(forked.transcript.path),
            }
    except (FileNotFoundError, InvalidSessionIdError, SessionBusy, ValueError, OSError) as exc:
        print(f"btr fork: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(_dump_json(payload))
    else:
        cache_lbl = "cache-shared" if payload["cache_shared"] else "fresh-cache"
        print(
            f"Forked {payload['parent_id']} -> {payload['session_id']} "
            f"({payload['title']!r}, fork@{payload['fork_item_index']}, {cache_lbl})"
        )
        print(f"  resume: btr --session {payload['session_id']}")
        print(f"  diff:   btr diff {payload['session_id']}")
    return 0


def cmd_diff(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr diff <branch_id> [--into TARGET]` or `btr diff <target_id> <branch_id>`."""
    p = argparse.ArgumentParser(
        prog="btr diff",
        description=(
            "Inspect a forked branch's divergence, item indices, and token budgets across "
            "squash / pruned / replay without mutating either session."
        ),
    )
    p.add_argument("first", help="Branch session ID (or target session ID when 2 positional IDs are given)")
    p.add_argument("second", nargs="?", default=None, help="Optional branch session ID when first is the target")
    p.add_argument("--into", dest="target", default=None, help="Explicit target session ID (default: branch's parent)")
    p.add_argument("--force", action="store_true", help="Inspect full post-fork divergence even if already merged")
    p.add_argument("--json", action="store_true", help="Emit JSON diff object on stdout")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    try:
        home = ensure_home(args.home)
        store = SessionStore(home)
        if args.second is not None:
            if args.target is not None:
                raise ValueError("cannot specify both two positional session IDs and --into")
            target_id = store.resolve(args.first)
            branch_id = store.resolve(args.second)
            with store.open_readonly(target_id) as target_sess, store.open_readonly(branch_id) as branch_sess:
                diff = session_ops.diff_branch(target_sess, branch_sess, force=args.force)
        else:
            branch_id = store.resolve(args.first)
            with store.open_readonly(branch_id) as branch_sess:
                if args.target:
                    target_id = store.resolve(args.target)
                elif branch_sess.meta.parent_id:
                    target_id = store.resolve(branch_sess.meta.parent_id)
                else:
                    env_sid = (os.environ.get("BTR_SESSION_ID") or "").strip()
                    if not env_sid:
                        raise ValueError(
                            f"branch {branch_id!r} has no parent_id; specify --into <target_id> or pass `<target> <branch>`"
                        )
                    target_id = store.resolve(env_sid)
                with store.open_readonly(target_id) as target_sess:
                    diff = session_ops.diff_branch(target_sess, branch_sess, force=args.force)
    except (FileNotFoundError, InvalidSessionIdError, TranscriptValidationError, ValueError, OSError) as exc:
        print(f"btr diff: {exc}", file=sys.stderr)
        return 1

    if args.json:
        data = dataclasses.asdict(diff)
        data["preview_items"] = [
            {"index": idx, "role": role, "preview": prev} for idx, role, prev in diff.preview_items
        ]
        print(_dump_json(data))
    else:
        print(format_branch_diff(diff, sanitize=True))
    return 0


def cmd_merge(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr merge <branch_id...> [--into TARGET] [--mode squash|pruned|replay] ...`."""
    p = argparse.ArgumentParser(
        prog="btr merge",
        description="Fold one or more forked branches into a target session (append-only, incremental).",
    )
    p.add_argument("branches", nargs="+", help="One or more branch session IDs or prefixes to merge")
    p.add_argument(
        "--into",
        dest="target",
        default=None,
        help="Target session ID (default: common parent_id of branch(es), or $BTR_SESSION_ID)",
    )
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument("--mode", choices=("squash", "pruned", "replay"), default=None, help="Merge mode")
    mode_group.add_argument("--squash", action="store_true", help="Compact branch into a single summary note (default)")
    mode_group.add_argument(
        "--pruned",
        action="store_true",
        help="Keep reasoning & tool calls verbatim while compacting bulky tool outputs",
    )
    mode_group.add_argument("--replay", action="store_true", help="Replay full post-fork divergence items")
    p.add_argument("--summary", default=None, help="Explicit summary text (squash or header note)")
    p.add_argument("--items", dest="items_spec", default=None, help="Cherry-pick divergence indices (e.g. 0:3,5)")
    p.add_argument("--force", action="store_true", help="Re-merge full divergence ignoring prior merge cursor")
    p.add_argument("--dry-run", action="store_true", help="Preview merge impact without mutating the target session")
    p.add_argument("--json", action="store_true", help="Emit JSON result envelope on stdout")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    mode: session_ops.MergeMode = "squash"
    if args.mode is not None:
        mode = args.mode
    elif args.replay:
        mode = "replay"
    elif args.pruned:
        mode = "pruned"

    if len(args.branches) > 1 and args.items_spec is not None:
        print("btr merge: --items can only be used when merging a single branch", file=sys.stderr)
        return 1

    try:
        home = ensure_home(args.home)
        store = SessionStore(home)
        branch_ids = [store.resolve(q) for q in args.branches]

        # Determine target session ID.
        if args.target:
            target_id = store.resolve(args.target)
        else:
            parents: set[str] = set()
            for bid in branch_ids:
                with store.open_readonly(bid) as bs:
                    if bs.meta.parent_id:
                        parents.add(bs.meta.parent_id)
            if len(parents) == 1:
                target_id = store.resolve(next(iter(parents)))
            else:
                env_sid = (os.environ.get("BTR_SESSION_ID") or "").strip()
                if env_sid:
                    target_id = store.resolve(env_sid)
                else:
                    raise ValueError(
                        "could not infer target session (branches have no single common parent_id); pass --into <target_id>"
                    )

        for bid in branch_ids:
            if bid == target_id:
                raise ValueError("cannot merge a session into itself")

        opener = store.open_readonly if args.dry_run else store.open
        with contextlib.ExitStack() as stack:
            target_sess: Session = stack.enter_context(opener(target_id))
            branch_sessions: list[Session] = [stack.enter_context(opener(bid)) for bid in branch_ids]
            result: session_ops.MergeResult | session_ops.MultiMergeResult
            if len(branch_sessions) == 1:
                result = session_ops.merge(
                    target_sess,
                    branch_sessions[0],
                    mode=mode,
                    summary=args.summary,
                    items_spec=args.items_spec,
                    force=args.force,
                    dry_run=args.dry_run,
                )
            else:
                result = session_ops.merge_many(
                    target_sess,
                    branch_sessions,
                    mode=mode,
                    summary=args.summary,
                    force=args.force,
                    dry_run=args.dry_run,
                )
    except (
        FileNotFoundError,
        InvalidSessionIdError,
        SessionBusy,
        TranscriptValidationError,
        ValueError,
        OSError,
    ) as exc:
        print(f"btr merge: {exc}", file=sys.stderr)
        return 1

    if args.json:
        if isinstance(result, session_ops.MultiMergeResult):
            payload: dict[str, Any] = {
                "target_session_id": target_id,
                "mode": result.mode,
                "dry_run": result.dry_run,
                "est_tokens_added": result.est_tokens_added,
                "merged": [dataclasses.asdict(m) for m in result.merged],
                "skipped": [{"branch_session_id": b, "reason": r} for b, r in result.skipped],
            }
        else:
            payload = {"target_session_id": target_id, **dataclasses.asdict(result)}
        print(_dump_json(payload))
    else:
        print(format_merge_message(result))
    return 0


def cmd_tree(argv: list[str], *, default_home: str | None = None) -> int:
    """`btr tree [session_id] [--limit N] [--home HOME] [--json]`."""
    p = argparse.ArgumentParser(
        prog="btr tree",
        description="Render the fork/merge lineage DAG of saved btr sessions read-only.",
    )
    p.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="Optional session ID or prefix to focus on its lineage component (default: show recent forest)",
    )
    p.add_argument("--limit", type=int, default=200, help="Maximum sessions to include (default: 200)")
    p.add_argument("--json", action="store_true", help="Emit JSON tree structure on stdout")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    if args.limit < 1:
        print("btr tree: --limit must be >= 1", file=sys.stderr)
        return 1

    try:
        home = ensure_home(args.home)
        db_path = memory_db_path(home)
        if not db_path.is_file():
            if args.json:
                print(_dump_json({"focus_session_id": "", "roots": [], "nodes": {}, "children": {}, "total_nodes": 0, "truncated": False}))
            else:
                print("(no sessions yet)")
            return 0

        focus_id: str | None = None
        if args.session_id:
            store = SessionStore(home)
            try:
                focus_id = store.resolve(args.session_id)
            except FileNotFoundError:
                focus_id = args.session_id.strip()

        with MemoryReader(db_path) as reader:
            tree = reader.session_tree(focus_id, source="btr", limit=args.limit)
    except (FileNotFoundError, InvalidSessionIdError, sqlite3.Error, ValueError, OSError) as exc:
        print(f"btr tree: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(_dump_json(tree))
    else:
        current_sid = focus_id or (os.environ.get("BTR_SESSION_ID") or "").strip() or None
        print(format_session_tree(tree, current_session_id=current_sid, sanitize=True))
    return 0
