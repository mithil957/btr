"""Dream-session-only write CLI (`dream put | apply | artifact | archive`) staging validated ops in scratch."""
from __future__ import annotations

import argparse
import contextlib
import json
import mimetypes
import os
import stat
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import write_bytes_atomic
from .dream_shell import (
    DEFAULT_MAX_ARTIFACT_BYTES,
    DREAM_ARTIFACTS_STAGE_DIRNAME,
    DREAM_OPS_FILENAME,
    sanitize_artifact_filename,
)
from .memory.store import (
    DREAM_STATUSES,
    normalize_dream_scope,
    validate_dream_id,
    validate_dream_status,
)

__all__ = [
    "build_parser",
    "main",
    "parse_citation_spec",
    "parse_link_spec",
]


def _require_dream_env() -> tuple[str, Path, int]:
    """Ensure this CLI is running inside an active `btr dream` session with valid staging paths."""
    run_id = (os.environ.get("BTR_DREAM_RUN_ID") or "").strip()
    raw_stage = (os.environ.get("BTR_DREAM_STAGE_DIR") or "").strip()
    if not run_id or not raw_stage:
        raise PermissionError(
            "dream write commands are only available inside an active `btr dream` session "
            "(BTR_DREAM_RUN_ID and BTR_DREAM_STAGE_DIR must be set)."
        )
    stage_dir = Path(raw_stage).expanduser().resolve()
    if not stage_dir.is_dir():
        raise PermissionError(f"dream staging directory does not exist: {stage_dir}")
    raw_cap = (os.environ.get("BTR_DREAM_MAX_ARTIFACT_BYTES") or "").strip()
    max_bytes = DEFAULT_MAX_ARTIFACT_BYTES
    if raw_cap.isdigit() and int(raw_cap) > 0:
        max_bytes = int(raw_cap)
    return run_id, stage_dir, max_bytes


def parse_link_spec(raw: str) -> dict[str, Any]:
    """Parse `--link rel:target[:note]` (or a JSON object) into a normalized link dict."""
    s = raw.strip()
    if not s:
        raise ValueError("link specification cannot be empty")
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except ValueError as exc:
            raise ValueError(f"invalid JSON link spec: {exc}") from exc
        if not isinstance(obj, dict) or not obj.get("rel") or not obj.get("to"):
            raise ValueError("JSON link spec must be an object with non-empty 'rel' and 'to'")
        out: dict[str, Any] = {"rel": str(obj["rel"]).strip(), "to": validate_dream_id(str(obj["to"]))}
        if obj.get("note"):
            out["note"] = str(obj["note"]).strip()
        return out

    parts = s.split(":", 2)
    if len(parts) < 2:
        raise ValueError(f"invalid --link {raw!r} (expected rel:target or rel:target:note)")
    rel = parts[0].strip()
    target = parts[1].strip()
    if not rel or not target:
        raise ValueError(f"invalid --link {raw!r} (both rel and target must be non-empty)")
    res: dict[str, Any] = {"rel": rel, "to": validate_dream_id(target)}
    if len(parts) == 3 and parts[2].strip():
        res["note"] = parts[2].strip()
    return res


def parse_citation_spec(raw: str) -> dict[str, Any]:
    """Parse `--cite source:session_id[:seq|start-end]` (or a JSON object) into a normalized evidence dict."""
    s = raw.strip()
    if not s:
        raise ValueError("citation specification cannot be empty")
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except ValueError as exc:
            raise ValueError(f"invalid JSON citation spec: {exc}") from exc
        if not isinstance(obj, dict) or not obj.get("source") or not obj.get("session_id"):
            raise ValueError("JSON citation spec must be an object with non-empty 'source' and 'session_id'")
        return dict(obj)

    parts = s.split(":", 2)
    if len(parts) < 2:
        raise ValueError(f"invalid --cite {raw!r} (expected source:session_id[:seq|start-end])")
    source = parts[0].strip()
    session_id = parts[1].strip()
    if not source or not session_id:
        raise ValueError(f"invalid --cite {raw!r} (both source and session_id must be non-empty)")
    out: dict[str, Any] = {"source": source, "session_id": session_id}
    if len(parts) == 3 and parts[2].strip():
        seq_raw = parts[2].strip()
        if "-" in seq_raw:
            a, b = seq_raw.split("-", 1)
            try:
                start_seq, end_seq = int(a.strip()), int(b.strip())
            except ValueError as exc:
                raise ValueError(f"invalid seq range in --cite {raw!r}") from exc
            if start_seq < 0 or end_seq < start_seq:
                raise ValueError(f"invalid seq range in --cite {raw!r} (must have 0 <= start <= end)")
            out["seq"] = [start_seq, end_seq]
        else:
            try:
                single = int(seq_raw)
            except ValueError as exc:
                raise ValueError(f"invalid seq in --cite {raw!r}") from exc
            if single < 0:
                raise ValueError(f"invalid negative seq in --cite {raw!r}")
            out["seq"] = [single]
    return out


def _read_regular_source_file(path: Path, *, max_bytes: int) -> bytes:
    """Read raw bytes from a local non-symlink regular file enforcing *max_bytes*."""
    if path.is_symlink():
        raise ValueError(f"artifact source cannot be a symlink: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ValueError(f"cannot open artifact source {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"artifact source must be a regular file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(
                f"artifact source {path} exceeds max size ({st.st_size} > {max_bytes} bytes)"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"artifact source {path} exceeded max size while reading (> {max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _stage_artifact_bytes(
    *,
    stage_dir: Path,
    raw_bytes: bytes,
    raw_name: str,
) -> tuple[str, str]:
    """Atomically write *raw_bytes* under `<stage_dir>/.dream_artifacts/` using a sanitized filename."""
    artifacts_dir = stage_dir / DREAM_ARTIFACTS_STAGE_DIRNAME
    if artifacts_dir.is_symlink():
        raise ValueError("dream artifact staging directory cannot be a symlink")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    dest_name = sanitize_artifact_filename(raw_name)
    staged_name = f"{uuid.uuid4().hex[:10]}_{dest_name}"
    target = artifacts_dir / staged_name
    write_bytes_atomic(target, raw_bytes)
    return staged_name, dest_name


def _append_staged_ops(stage_dir: Path, ops: list[dict[str, Any]]) -> None:
    """Append compact JSONL lines to `<stage_dir>/.dream_ops.jsonl`, refusing symlinks."""
    ops_path = stage_dir / DREAM_OPS_FILENAME
    if ops_path.is_symlink():
        raise ValueError(f"staging file cannot be a symlink: {ops_path}")
    payload = "".join(json.dumps(op, ensure_ascii=False, separators=(",", ":")) + "\n" for op in ops).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(ops_path), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"staging file must be a regular file: {ops_path}")
        view = memoryview(payload)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write to staging file")
            written += n
    finally:
        os.close(fd)


def _parse_json_object_arg(raw: str | None, *, flag: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{flag} must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{flag} must be a JSON object")
    return parsed


def _validate_and_normalize_op(
    raw: Any,
    *,
    idx: int,
    run_id: str,
    max_artifact_bytes: int,
) -> tuple[dict[str, Any], tuple[bytes, str] | None]:
    """Validate one op dict completely in memory before staging anything on disk."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"op[{idx}] must be a JSON object")
    op_name = str(raw.get("op") or "").strip().lower()
    if op_name not in ("put", "artifact", "archive"):
        raise ValueError(f"op[{idx}] invalid op {op_name!r} (expected: put, artifact, archive)")
    row_id = validate_dream_id(str(raw.get("id") or ""))

    if op_name == "archive":
        raw_status = raw.get("status")
        status_val = validate_dream_status(str(raw_status)) if raw_status is not None else "archived"
        if status_val == "active":
            raise ValueError(f"op[{idx}] archive status must be 'archived' or 'superseded', not 'active'")
        op_out: dict[str, Any] = {
            "op": "archive",
            "id": row_id,
            "dream_id": run_id,
            "status": status_val,
        }
        if raw.get("reason"):
            op_out["reason"] = str(raw["reason"])
        return op_out, None

    op_out = {
        "op": op_name,
        "id": row_id,
        "dream_id": run_id,
    }
    if "kind" in raw and raw["kind"] is not None:
        op_out["kind"] = str(raw["kind"]).strip() or ("artifact" if op_name == "artifact" else "note")
    elif op_name == "artifact":
        op_out["kind"] = "artifact"
    if "scope" in raw and raw["scope"] is not None:
        op_out["scope"] = normalize_dream_scope(str(raw["scope"]))
    if "title" in raw and raw["title"] is not None:
        op_out["title"] = str(raw["title"])
    if "content" in raw and raw["content"] is not None:
        op_out["content"] = str(raw["content"])
    if "status" in raw and raw["status"] is not None:
        op_out["status"] = validate_dream_status(str(raw["status"]))

    raw_payload = raw.get("payload")
    if raw_payload is not None:
        if not isinstance(raw_payload, Mapping):
            raise ValueError(f"op[{idx}] payload must be a JSON object")
        op_out["payload"] = dict(raw_payload)
    if "merge_payload" in raw:
        op_out["merge_payload"] = bool(raw["merge_payload"])

    if "tags" in raw and raw["tags"] is not None:
        if not isinstance(raw["tags"], list):
            raise ValueError(f"op[{idx}] tags must be a JSON array")
        existing_p = op_out.get("payload")
        payload_dict: dict[str, Any] = dict(existing_p) if isinstance(existing_p, Mapping) else {}
        payload_dict["tags"] = [str(t) for t in raw["tags"]]
        op_out["payload"] = payload_dict
        if "merge_payload" not in raw and raw_payload is None:
            op_out["merge_payload"] = True

    if "links" in raw and raw["links"] is not None:
        if not isinstance(raw["links"], list):
            raise ValueError(f"op[{idx}] links must be a JSON array")
        norm_links: list[dict[str, Any]] = []
        for l_idx, lnk in enumerate(raw["links"]):
            if isinstance(lnk, str):
                norm_links.append(parse_link_spec(lnk))
            elif isinstance(lnk, Mapping) and lnk.get("rel") and lnk.get("to"):
                entry: dict[str, Any] = {
                    "rel": str(lnk["rel"]).strip(),
                    "to": validate_dream_id(str(lnk["to"])),
                }
                if lnk.get("note"):
                    entry["note"] = str(lnk["note"]).strip()
                norm_links.append(entry)
            else:
                raise ValueError(f"op[{idx}].links[{l_idx}] must be an object with 'rel' and 'to' or 'rel:target'")
        op_out["links"] = norm_links

    if "evidence" in raw and raw["evidence"] is not None:
        if not isinstance(raw["evidence"], list):
            raise ValueError(f"op[{idx}] evidence must be a JSON array")
        norm_ev: list[dict[str, Any]] = []
        for e_idx, ev in enumerate(raw["evidence"]):
            if isinstance(ev, str):
                norm_ev.append(parse_citation_spec(ev))
            elif isinstance(ev, Mapping) and ev.get("source") and ev.get("session_id"):
                norm_ev.append(dict(ev))
            else:
                raise ValueError(
                    f"op[{idx}].evidence[{e_idx}] must be an object with 'source' and 'session_id' or 'source:session_id'"
                )
        op_out["evidence"] = norm_ev

    artifact_blob: tuple[bytes, str] | None = None
    if op_name == "artifact":
        raw_local = raw.get("file") or raw.get("local_file") or raw.get("path")
        if not raw_local or not isinstance(raw_local, str):
            raise ValueError(f"op[{idx}] artifact op requires 'file' (path to a local file in scratch)")
        local_path = Path(raw_local).expanduser()
        raw_bytes = _read_regular_source_file(local_path, max_bytes=max_artifact_bytes)
        art_name = str(raw.get("artifact_name") or raw.get("name") or local_path.name)
        if raw.get("media_type"):
            op_out["media_type"] = str(raw["media_type"])
        else:
            op_out["media_type"] = mimetypes.guess_type(art_name)[0] or "application/octet-stream"
        artifact_blob = (raw_bytes, art_name)

    return op_out, artifact_blob


def _parse_apply_stream(raw_text: str) -> list[Any]:
    """Parse either a JSON array, a single JSON object, or JSONL stream into a list of raw op items."""
    text = raw_text.strip()
    if not text:
        raise ValueError("empty input to `dream apply`")
    if text.startswith("["):
        try:
            arr = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"invalid JSON array: {exc}") from exc
        if not isinstance(arr, list):
            raise ValueError("expected a JSON array")
        if not arr:
            raise ValueError("JSON array contains no operations")
        return arr

    # Try single JSON object first (handles pretty-printed multi-line single object cleanly).
    try:
        single = json.loads(text)
    except ValueError:
        single = None
    if isinstance(single, dict):
        return [single]

    # Otherwise parse as JSONL (one JSON object per non-empty line).
    items: list[Any] = []
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        s = raw_line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError as exc:
            raise ValueError(f"JSONL line {line_no}: invalid JSON ({exc})") from exc
        items.append(obj)
    if not items:
        raise ValueError("no operations found in input")
    return items


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dream",
        description="Dream-session write CLI (stages validated ops in scratch for atomic host commit).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  dream put my-lesson --kind lesson --scope /repo --title "Title" --content "Body" --tag sqlite --cite btr:<sid>:0-2\n'
            '  dream artifact ./script.py --id art-script --title "Helper" --scope /repo --link relates_to:my-lesson\n'
            '  dream archive old-id --status superseded --reason "merged into my-lesson"\n'
            "  dream apply <<'JSON'\n"
            '  [{"op":"put","id":"my-lesson","kind":"lesson","scope":"/repo","title":"Title","content":"Body",\n'
            '    "tags":["tag1"],"links":["relates_to:other"],"evidence":["btr:<sid>:0-2"]},\n'
            '   {"op":"artifact","id":"art-1","title":"Report","file":"./report.md","scope":"/repo"},\n'
            '   {"op":"archive","id":"old-id","status":"superseded","reason":"replaced"}]\n'
            "  JSON\n"
            "Notes: ids must have no spaces; status is active|superseded|archived; links accept rel:target[:note]; "
            "evidence accepts source:session_id[:seq|start-end]."
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_put = sub.add_parser("put", help="Create or update a dream row")
    p_put.add_argument("id", help="Stable dream slug or ID")
    p_put.add_argument("--kind", default=None, help="Freeform kind (note, lesson, fact, procedure, project...)")
    p_put.add_argument("--scope", default=None, help="Scope ('' for global, or normalized workdir/project/topic)")
    p_put.add_argument("--title", default=None, help="Short title")
    content_grp = p_put.add_mutually_exclusive_group()
    content_grp.add_argument("--content", default=None, help="Body text (Markdown or plain text)")
    content_grp.add_argument("--stdin", action="store_true", help="Read body content from stdin")
    p_put.add_argument(
        "--status",
        choices=tuple(sorted(DREAM_STATUSES)),
        default=None,
        help="Status (default: active for new rows; preserved on updates)",
    )
    payload_grp = p_put.add_mutually_exclusive_group()
    payload_grp.add_argument("--payload", default=None, help="Replace payload_json with this JSON object")
    payload_grp.add_argument("--merge-payload", default=None, help="Shallow-merge this JSON object into payload_json")
    p_put.add_argument("--tag", action="append", default=[], help="Add tag to payload_json.tags (repeatable)")
    p_put.add_argument("--link", action="append", default=[], help="Add link `rel:target[:note]` (repeatable)")
    p_put.add_argument(
        "--cite",
        action="append",
        default=[],
        help="Add raw provenance `source:session_id[:seq|start-end]` (repeatable)",
    )

    p_apply = sub.add_parser(
        "apply",
        help="Stage a batch of put/artifact/archive ops from JSON array or JSONL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Input: JSON array ([{...}, ...]), single JSON object, or JSONL (one JSON object per line).\n"
            "Supported ops:\n"
            '  put:      {"op":"put","id":"slug","kind":"note|lesson|fact|procedure|...","scope":"","title":"...",\n'
            '             "content":"...","status":"active","tags":[...],"payload":{...},"merge_payload":false,\n'
            '             "links":[{"rel":"supersedes","to":"old-id","note":"..."} or "rel:target"],\n'
            '             "evidence":[{"source":"btr","session_id":"...","seq":[0,2]} or "btr:sid:0-2"]}\n'
            '  artifact: {"op":"artifact","id":"slug","title":"...","file":"./local_file","scope":"","content":"..."}\n'
            '  archive:  {"op":"archive","id":"slug","status":"archived|superseded","reason":"..."}\n'
            "Whole batch is validated before staging; any invalid op aborts the batch with zero writes."
        ),
    )
    p_apply.add_argument("file", nargs="?", default="-", help="Path to JSON/JSONL file, or '-' for stdin (default)")

    p_art = sub.add_parser("artifact", help="Stage a generated local file as a persistent dream artifact")
    p_art.add_argument("local_file", help="Path to local regular file (symlinks rejected)")
    p_art.add_argument("--id", required=True, help="Stable dream slug or ID for this artifact")
    p_art.add_argument("--title", required=True, help="Short title describing the artifact")
    p_art.add_argument("--kind", default="artifact", help="Dream kind (default: artifact)")
    p_art.add_argument("--scope", default="", help="Scope ('' for global or project/workdir)")
    art_content_grp = p_art.add_mutually_exclusive_group()
    art_content_grp.add_argument("--content", default="", help="Summary/notes about the artifact")
    art_content_grp.add_argument("--stdin", action="store_true", help="Read summary/notes from stdin")
    p_art.add_argument("--name", default=None, help="Override stored artifact filename")
    p_art.add_argument("--media-type", default=None, help="Override MIME type")
    p_art.add_argument(
        "--status",
        choices=tuple(sorted(DREAM_STATUSES)),
        default="active",
        help="Status (default: active)",
    )
    art_payload_grp = p_art.add_mutually_exclusive_group()
    art_payload_grp.add_argument("--payload", default=None, help="Replace payload_json with this JSON object")
    art_payload_grp.add_argument("--merge-payload", default=None, help="Shallow-merge JSON object into payload_json")
    p_art.add_argument("--tag", action="append", default=[], help="Add tag (repeatable)")
    p_art.add_argument("--link", action="append", default=[], help="Add link `rel:target[:note]` (repeatable)")
    p_art.add_argument("--cite", action="append", default=[], help="Add citation `source:session_id[:seq]` (repeatable)")

    p_arch = sub.add_parser("archive", help="Soft-archive or mark a dream row superseded")
    p_arch.add_argument("id", help="Target dream row ID")
    p_arch.add_argument(
        "--status",
        choices=("archived", "superseded"),
        default="archived",
        help="Target status (default: archived)",
    )
    p_arch.add_argument("--reason", default="", help="Optional reason recorded in payload_json.archive_reason")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_id, stage_dir, max_bytes = _require_dream_env()
    except PermissionError as exc:
        print(f"dream: {exc}", file=sys.stderr)
        return 2

    try:
        if args.cmd == "put":
            row_id = validate_dream_id(args.id)
            content = sys.stdin.read() if args.stdin else args.content
            payload = _parse_json_object_arg(args.payload, flag="--payload")
            merge_payload_obj = _parse_json_object_arg(args.merge_payload, flag="--merge-payload")
            merge_flag = merge_payload_obj is not None
            effective_payload = merge_payload_obj if merge_flag else payload

            if args.tag:
                if effective_payload is None:
                    effective_payload = {}
                    merge_flag = True
                existing_tags = effective_payload.get("tags")
                tags_list = list(existing_tags) if isinstance(existing_tags, list) else []
                for t in args.tag:
                    if t not in tags_list:
                        tags_list.append(t)
                effective_payload["tags"] = tags_list

            links = [parse_link_spec(x) for x in args.link] if args.link else None
            evidence = [parse_citation_spec(x) for x in args.cite] if args.cite else None

            op: dict[str, Any] = {
                "op": "put",
                "id": row_id,
                "dream_id": run_id,
            }
            if args.kind is not None:
                op["kind"] = args.kind
            if args.scope is not None:
                op["scope"] = normalize_dream_scope(args.scope)
            if args.title is not None:
                op["title"] = args.title
            if content is not None:
                op["content"] = content
            if args.status is not None:
                op["status"] = validate_dream_status(args.status)
            if effective_payload is not None:
                op["payload"] = effective_payload
                op["merge_payload"] = merge_flag
            if links:
                op["links"] = links
            if evidence:
                op["evidence"] = evidence

            _append_staged_ops(stage_dir, [op])
            print(f"staged put: {row_id}")
            return 0

        if args.cmd == "apply":
            if args.file == "-":
                raw_text = sys.stdin.read()
            else:
                raw_text = Path(args.file).expanduser().read_text(encoding="utf-8")
            raw_items = _parse_apply_stream(raw_text)

            # Validate the ENTIRE batch in memory before staging any file or appending any line.
            prepared: list[tuple[dict[str, Any], tuple[bytes, str] | None]] = []
            for idx, item in enumerate(raw_items):
                prepared.append(
                    _validate_and_normalize_op(
                        item,
                        idx=idx,
                        run_id=run_id,
                        max_artifact_bytes=max_bytes,
                    )
                )

            staged_artifacts: list[Path] = []
            final_ops: list[dict[str, Any]] = []
            try:
                for op_dict, blob in prepared:
                    if blob is not None:
                        raw_bytes, art_name = blob
                        staged_name, dest_name = _stage_artifact_bytes(
                            stage_dir=stage_dir,
                            raw_bytes=raw_bytes,
                            raw_name=art_name,
                        )
                        staged_artifacts.append(stage_dir / DREAM_ARTIFACTS_STAGE_DIRNAME / staged_name)
                        op_dict["staged_file"] = staged_name
                        op_dict["artifact_name"] = dest_name
                    final_ops.append(op_dict)
                _append_staged_ops(stage_dir, final_ops)
            except BaseException:
                for p_art in staged_artifacts:
                    with contextlib.suppress(OSError):
                        p_art.unlink(missing_ok=True)
                raise

            print(f"staged apply: {len(final_ops)} op(s)")
            return 0

        if args.cmd == "artifact":
            row_id = validate_dream_id(args.id)
            local_path = Path(args.local_file).expanduser()
            raw_bytes = _read_regular_source_file(local_path, max_bytes=max_bytes)
            art_name = args.name if args.name else local_path.name
            content = sys.stdin.read() if args.stdin else args.content
            payload = _parse_json_object_arg(args.payload, flag="--payload")
            merge_payload_obj = _parse_json_object_arg(args.merge_payload, flag="--merge-payload")
            merge_flag = merge_payload_obj is not None
            effective_payload = merge_payload_obj if merge_flag else payload

            if args.tag:
                if effective_payload is None:
                    effective_payload = {}
                    merge_flag = True
                existing_tags = effective_payload.get("tags")
                tags_list = list(existing_tags) if isinstance(existing_tags, list) else []
                for t in args.tag:
                    if t not in tags_list:
                        tags_list.append(t)
                effective_payload["tags"] = tags_list

            links = [parse_link_spec(x) for x in args.link] if args.link else None
            evidence = [parse_citation_spec(x) for x in args.cite] if args.cite else None

            staged_name, dest_name = _stage_artifact_bytes(
                stage_dir=stage_dir,
                raw_bytes=raw_bytes,
                raw_name=art_name,
            )
            media_type = args.media_type or mimetypes.guess_type(dest_name)[0] or "application/octet-stream"
            op = {
                "op": "artifact",
                "id": row_id,
                "kind": args.kind.strip() or "artifact",
                "scope": normalize_dream_scope(args.scope),
                "title": args.title,
                "content": content,
                "status": validate_dream_status(args.status),
                "dream_id": run_id,
                "staged_file": staged_name,
                "artifact_name": dest_name,
                "media_type": media_type,
            }
            if effective_payload is not None:
                op["payload"] = effective_payload
                op["merge_payload"] = merge_flag
            if links:
                op["links"] = links
            if evidence:
                op["evidence"] = evidence

            _append_staged_ops(stage_dir, [op])
            print(f"staged artifact: {row_id} ({dest_name}, {len(raw_bytes)} bytes)")
            return 0

        if args.cmd == "archive":
            row_id = validate_dream_id(args.id)
            op = {
                "op": "archive",
                "id": row_id,
                "dream_id": run_id,
                "status": validate_dream_status(args.status),
            }
            if args.reason:
                op["reason"] = args.reason
            _append_staged_ops(stage_dir, [op])
            print(f"staged archive: {row_id} ({args.status})")
            return 0

        print(f"dream: unknown command {args.cmd!r}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"dream: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
