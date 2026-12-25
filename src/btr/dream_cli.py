"""Dream-session-only write CLI (`dream put | apply | artifact | archive`) powered by `cyclopts`."""
from __future__ import annotations

import contextlib
import json
import mimetypes
import os
import stat
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import cyclopts
from cyclopts import Parameter

from .cli_schemas import run_cli_app
from .config import write_bytes_atomic
from .dream_shell import (
    DEFAULT_MAX_ARTIFACT_BYTES,
    DREAM_ARTIFACTS_STAGE_DIRNAME,
    DREAM_OPS_FILENAME,
    sanitize_artifact_filename,
)
from .memory.store import normalize_dream_scope, validate_dream_id, validate_dream_status

__all__ = ["build_parser", "main", "parse_citation_spec", "parse_link_spec"]
type DreamStatusOpt = Literal["active", "archived", "superseded"]


def _require_dream_env() -> tuple[str, Path, int]:
    run_id = (os.environ.get("BTR_DREAM_RUN_ID") or "").strip()
    raw_stage = (os.environ.get("BTR_DREAM_STAGE_DIR") or "").strip()
    if not run_id or not raw_stage:
        raise PermissionError("dream write commands are only available inside an active `btr dream` session (BTR_DREAM_RUN_ID and BTR_DREAM_STAGE_DIR must be set).")
    stage_dir = Path(raw_stage).expanduser().resolve()
    if not stage_dir.is_dir():
        raise PermissionError(f"dream staging directory does not exist: {stage_dir}")
    raw_cap = (os.environ.get("BTR_DREAM_MAX_ARTIFACT_BYTES") or "").strip()
    return run_id, stage_dir, int(raw_cap) if raw_cap.isdigit() and int(raw_cap) > 0 else DEFAULT_MAX_ARTIFACT_BYTES


def parse_link_spec(raw: str) -> dict[str, Any]:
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
        return {"rel": str(obj["rel"]).strip(), "to": validate_dream_id(str(obj["to"])), **({"note": str(obj["note"]).strip()} if obj.get("note") else {})}
    parts = s.split(":", 2)
    if len(parts) < 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(f"invalid --link {raw!r} (expected rel:target or rel:target:note)")
    return {"rel": parts[0].strip(), "to": validate_dream_id(parts[1].strip()), **({"note": parts[2].strip()} if len(parts) == 3 and parts[2].strip() else {})}


def parse_citation_spec(raw: str) -> dict[str, Any]:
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
    if len(parts) < 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(f"invalid --cite {raw!r} (expected source:session_id[:seq|start-end])")
    out: dict[str, Any] = {"source": parts[0].strip(), "session_id": parts[1].strip()}
    if len(parts) == 3 and (seq_raw := parts[2].strip()):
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
            raise ValueError(f"artifact source {path} exceeds max size ({st.st_size} > {max_bytes} bytes)")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, 65536):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"artifact source {path} exceeded max size while reading (> {max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _stage_artifact_bytes(*, stage_dir: Path, raw_bytes: bytes, raw_name: str) -> tuple[str, str]:
    artifacts_dir = stage_dir / DREAM_ARTIFACTS_STAGE_DIRNAME
    if artifacts_dir.is_symlink():
        raise ValueError("dream artifact staging directory cannot be a symlink")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    dest_name = sanitize_artifact_filename(raw_name)
    staged_name = f"{uuid.uuid4().hex[:10]}_{dest_name}"
    write_bytes_atomic(artifacts_dir / staged_name, raw_bytes)
    return staged_name, dest_name


def _append_staged_ops(stage_dir: Path, ops: list[dict[str, Any]]) -> None:
    ops_path = stage_dir / DREAM_OPS_FILENAME
    if ops_path.is_symlink():
        raise ValueError(f"staging file cannot be a symlink: {ops_path}")
    payload = "".join(json.dumps(op, ensure_ascii=False, separators=(",", ":")) + "\n" for op in ops).encode("utf-8")
    fd = os.open(str(ops_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"staging file must be a regular file: {ops_path}")
        view, written = memoryview(payload), 0
        while written < len(view):
            if (n := os.write(fd, view[written:])) <= 0:
                raise OSError("short write to staging file")
            written += n
    finally:
        os.close(fd)


def _parse_json_obj(raw: str | None, *, flag: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{flag} must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{flag} must be a JSON object")
    return parsed


def _merge_payload_and_tags(payload_raw: str | None, merge_raw: str | None, tags: list[str] | None) -> tuple[dict[str, Any] | None, bool]:
    if payload_raw is not None and merge_raw is not None:
        raise ValueError("cannot combine --payload and --merge-payload")
    merge_flag = merge_raw is not None
    eff = _parse_json_obj(merge_raw, flag="--merge-payload") if merge_flag else _parse_json_obj(payload_raw, flag="--payload")
    if tags:
        if eff is None:
            eff, merge_flag = {}, True
        cur = list(eff["tags"]) if isinstance(eff.get("tags"), list) else []
        eff["tags"] = [*cur, *(t for t in tags if t not in cur)]
    return eff, merge_flag


def _validate_and_normalize_op(raw: Any, *, idx: int, run_id: str, max_artifact_bytes: int) -> tuple[dict[str, Any], tuple[bytes, str] | None]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"op[{idx}] must be a JSON object")
    op_name = str(raw.get("op") or "").strip().lower()
    if op_name not in ("put", "artifact", "archive"):
        raise ValueError(f"op[{idx}] invalid op {op_name!r} (expected: put, artifact, archive)")
    row_id = validate_dream_id(str(raw.get("id") or ""))

    if op_name == "archive":
        st_val = validate_dream_status(str(raw["status"])) if raw.get("status") is not None else "archived"
        if st_val == "active":
            raise ValueError(f"op[{idx}] archive status must be 'archived' or 'superseded', not 'active'")
        return {"op": "archive", "id": row_id, "dream_id": run_id, "status": st_val, **({"reason": str(raw["reason"])} if raw.get("reason") else {})}, None

    op_out: dict[str, Any] = {"op": op_name, "id": row_id, "dream_id": run_id}
    if raw.get("kind") is not None:
        op_out["kind"] = str(raw["kind"]).strip() or ("artifact" if op_name == "artifact" else "note")
    elif op_name == "artifact":
        op_out["kind"] = "artifact"
    if raw.get("scope") is not None:
        op_out["scope"] = normalize_dream_scope(str(raw["scope"]))
    for key in ("title", "content"):
        if raw.get(key) is not None:
            op_out[key] = str(raw[key])
    if raw.get("status") is not None:
        op_out["status"] = validate_dream_status(str(raw["status"]))
    if (rp := raw.get("payload")) is not None:
        if not isinstance(rp, Mapping):
            raise ValueError(f"op[{idx}] payload must be a JSON object")
        op_out["payload"] = dict(rp)
    if "merge_payload" in raw:
        op_out["merge_payload"] = bool(raw["merge_payload"])
    if raw.get("tags") is not None:
        if not isinstance(raw["tags"], list):
            raise ValueError(f"op[{idx}] tags must be a JSON array")
        p_dict = dict(op_out["payload"]) if isinstance(op_out.get("payload"), Mapping) else {}
        p_dict["tags"] = [str(t) for t in raw["tags"]]
        op_out["payload"] = p_dict
        if "merge_payload" not in raw and rp is None:
            op_out["merge_payload"] = True
    if raw.get("links") is not None:
        if not isinstance(raw["links"], list):
            raise ValueError(f"op[{idx}] links must be a JSON array")
        op_out["links"] = [
            parse_link_spec(lnk) if isinstance(lnk, str) else (
                {"rel": str(lnk["rel"]).strip(), "to": validate_dream_id(str(lnk["to"])), **({"note": str(lnk["note"]).strip()} if lnk.get("note") else {})}
                if isinstance(lnk, Mapping) and lnk.get("rel") and lnk.get("to")
                else (_ for _ in ()).throw(ValueError(f"op[{idx}].links[{i}] must be an object with 'rel' and 'to' or 'rel:target'"))
            )
            for i, lnk in enumerate(raw["links"])
        ]
    if raw.get("evidence") is not None:
        if not isinstance(raw["evidence"], list):
            raise ValueError(f"op[{idx}] evidence must be a JSON array")
        op_out["evidence"] = [
            parse_citation_spec(ev) if isinstance(ev, str) else (
                dict(ev) if isinstance(ev, Mapping) and ev.get("source") and ev.get("session_id")
                else (_ for _ in ()).throw(ValueError(f"op[{idx}].evidence[{i}] must be an object with 'source' and 'session_id' or 'source:session_id'"))
            )
            for i, ev in enumerate(raw["evidence"])
        ]
    blob: tuple[bytes, str] | None = None
    if op_name == "artifact":
        raw_local = raw.get("file") or raw.get("local_file") or raw.get("path")
        if not raw_local or not isinstance(raw_local, str):
            raise ValueError(f"op[{idx}] artifact op requires 'file' (path to a local file in scratch)")
        lp = Path(raw_local).expanduser()
        raw_bytes = _read_regular_source_file(lp, max_bytes=max_artifact_bytes)
        art_name = str(raw.get("artifact_name") or raw.get("name") or lp.name)
        op_out["media_type"] = str(raw["media_type"]) if raw.get("media_type") else (mimetypes.guess_type(art_name)[0] or "application/octet-stream")
        blob = (raw_bytes, art_name)
    return op_out, blob


def _parse_apply_stream(raw_text: str) -> list[Any]:
    text = raw_text.strip()
    if not text:
        raise ValueError("empty input to `dream apply`")
    if text.startswith("["):
        try:
            arr = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"invalid JSON array: {exc}") from exc
        if not isinstance(arr, list) or not arr:
            raise ValueError("JSON array contains no operations")
        return arr
    try:
        single = json.loads(text)
    except ValueError:
        single = None
    if isinstance(single, dict):
        return [single]
    items: list[Any] = []
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        if s := raw_line.strip():
            try:
                items.append(json.loads(s))
            except ValueError as exc:
                raise ValueError(f"JSONL line {line_no}: invalid JSON ({exc})") from exc
    if not items:
        raise ValueError("no operations found in input")
    return items


def build_parser() -> cyclopts.App:
    app = cyclopts.App(name="dream", help="Dream-session write CLI (stages validated ops in scratch for atomic host commit).", help_format="plaintext")

    @app.command
    def put(
        id: str,
        *,
        kind: str | None = None,
        scope: str | None = None,
        title: str | None = None,
        content: str | None = None,
        stdin: Annotated[bool, Parameter(negative="")] = False,
        status: DreamStatusOpt | None = None,
        payload: str | None = None,
        merge_payload: Annotated[str | None, Parameter(name="--merge-payload")] = None,
        tag: Annotated[list[str] | None, Parameter(consume_multiple=False)] = None,
        link: Annotated[list[str] | None, Parameter(consume_multiple=False)] = None,
        cite: Annotated[list[str] | None, Parameter(consume_multiple=False)] = None,
    ) -> int:
        run_id, stage_dir, _ = _require_dream_env()
        if content is not None and stdin:
            raise ValueError("cannot combine --content and --stdin")
        row_id = validate_dream_id(id)
        eff_payload, merge_flag = _merge_payload_and_tags(payload, merge_payload, tag)
        body = sys.stdin.read() if stdin else content
        op: dict[str, Any] = {
            "op": "put", "id": row_id, "dream_id": run_id,
            **({"kind": kind} if kind is not None else {}),
            **({"scope": normalize_dream_scope(scope)} if scope is not None else {}),
            **({"title": title} if title is not None else {}),
            **({"content": body} if body is not None else {}),
            **({"status": validate_dream_status(status)} if status is not None else {}),
            **({"payload": eff_payload, "merge_payload": merge_flag} if eff_payload is not None else {}),
            **({"links": [parse_link_spec(x) for x in link]} if link else {}),
            **({"evidence": [parse_citation_spec(x) for x in cite]} if cite else {}),
        }
        _append_staged_ops(stage_dir, [op])
        print(f"staged put: {row_id}")
        return 0

    @app.command
    def apply(file: str = "-") -> int:
        run_id, stage_dir, max_bytes = _require_dream_env()
        raw_text = sys.stdin.read() if file == "-" else Path(file).expanduser().read_text(encoding="utf-8")
        prepared = [_validate_and_normalize_op(item, idx=i, run_id=run_id, max_artifact_bytes=max_bytes) for i, item in enumerate(_parse_apply_stream(raw_text))]
        staged_arts: list[Path] = []
        final_ops: list[dict[str, Any]] = []
        try:
            for op_dict, blob in prepared:
                if blob is not None:
                    staged_name, dest_name = _stage_artifact_bytes(stage_dir=stage_dir, raw_bytes=blob[0], raw_name=blob[1])
                    staged_arts.append(stage_dir / DREAM_ARTIFACTS_STAGE_DIRNAME / staged_name)
                    op_dict.update(staged_file=staged_name, artifact_name=dest_name)
                final_ops.append(op_dict)
            _append_staged_ops(stage_dir, final_ops)
        except BaseException:
            for p_art in staged_arts:
                with contextlib.suppress(OSError):
                    p_art.unlink(missing_ok=True)
            raise
        print(f"staged apply: {len(final_ops)} op(s)")
        return 0

    @app.command
    def artifact(
        local_file: str,
        *,
        id: str,
        title: str,
        kind: str = "artifact",
        scope: str = "",
        content: str = "",
        stdin: Annotated[bool, Parameter(negative="")] = False,
        name: str | None = None,
        media_type: Annotated[str | None, Parameter(name="--media-type")] = None,
        status: DreamStatusOpt = "active",
        payload: str | None = None,
        merge_payload: Annotated[str | None, Parameter(name="--merge-payload")] = None,
        tag: Annotated[list[str] | None, Parameter(consume_multiple=False)] = None,
        link: Annotated[list[str] | None, Parameter(consume_multiple=False)] = None,
        cite: Annotated[list[str] | None, Parameter(consume_multiple=False)] = None,
    ) -> int:
        run_id, stage_dir, max_bytes = _require_dream_env()
        if content and stdin:
            raise ValueError("cannot combine --content and --stdin")
        row_id = validate_dream_id(id)
        lp = Path(local_file).expanduser()
        raw_bytes = _read_regular_source_file(lp, max_bytes=max_bytes)
        eff_payload, merge_flag = _merge_payload_and_tags(payload, merge_payload, tag)
        staged_name, dest_name = _stage_artifact_bytes(stage_dir=stage_dir, raw_bytes=raw_bytes, raw_name=name or lp.name)
        op: dict[str, Any] = {
            "op": "artifact", "id": row_id, "kind": kind.strip() or "artifact", "scope": normalize_dream_scope(scope),
            "title": title, "content": sys.stdin.read() if stdin else content, "status": validate_dream_status(status),
            "dream_id": run_id, "staged_file": staged_name, "artifact_name": dest_name,
            "media_type": media_type or mimetypes.guess_type(dest_name)[0] or "application/octet-stream",
            **({"payload": eff_payload, "merge_payload": merge_flag} if eff_payload is not None else {}),
            **({"links": [parse_link_spec(x) for x in link]} if link else {}),
            **({"evidence": [parse_citation_spec(x) for x in cite]} if cite else {}),
        }
        _append_staged_ops(stage_dir, [op])
        print(f"staged artifact: {row_id} ({dest_name}, {len(raw_bytes)} bytes)")
        return 0

    @app.command
    def archive(id: str, *, status: Literal["archived", "superseded"] = "archived", reason: str = "") -> int:
        run_id, stage_dir, _ = _require_dream_env()
        row_id = validate_dream_id(id)
        op: dict[str, Any] = {"op": "archive", "id": row_id, "dream_id": run_id, "status": validate_dream_status(status), **({"reason": reason} if reason else {})}
        _append_staged_ops(stage_dir, [op])
        print(f"staged archive: {row_id} ({status})")
        return 0

    return app


def main(argv: list[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    try:
        return run_cli_app(build_parser(), tokens, prog="dream")
    except PermissionError as exc:
        print(f"dream: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"dream: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
