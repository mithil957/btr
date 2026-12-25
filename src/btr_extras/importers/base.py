"""Shared byte-offset incremental JSONL importer runner for external harness transcripts."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from btr.memory import ImportCheckpoint, MemoryStore
from btr.types import EventRecord

HEADER_HASH_BYTES = 4096


@dataclass
class ImportSummary:
    """Aggregate statistics returned by `import_agy` and `import_copilot`."""

    sources_scanned: list[str] = field(default_factory=list)
    sessions_seen: int = 0
    sessions_imported: int = 0
    sessions_skipped_unchanged: int = 0
    sessions_skipped_btr_wrapper: int = 0
    events_inserted: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(slots=True, frozen=True, kw_only=True)
class SessionRecordMeta:
    """Normalized session metadata emitted by a transcript parser for `MemoryStore.upsert_session`."""

    cwd: str = ""
    title: str = ""
    model: str = ""
    parent_id: str = ""
    started_at: str = ""
    updated_at: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class JsonlSessionParser(Protocol):
    """Per-file stateful JSONL line parser plugged into `import_jsonl_sessions`."""

    is_wrapper: bool

    def feed(self, obj: dict[str, Any], next_seq: int) -> list[EventRecord]:
        """Parse one JSONL object starting at monotonic *next_seq* and return `EventRecord`s."""
        ...

    def build_session_meta(self) -> SessionRecordMeta:
        """Build session-level metadata from parsed lines and external metadata files."""
        ...


@dataclass(slots=True, frozen=True, kw_only=True)
class SessionCandidate:
    """One discovered external transcript file eligible for incremental import."""

    source: str
    session_id: str
    path: Path
    skip_as_wrapper: bool = False


class ParserFactory(Protocol):
    def __call__(self, candidate: SessionCandidate, /, *, resuming: bool) -> JsonlSessionParser: ...


@dataclass(slots=True, frozen=True, kw_only=True)
class _TailResult:
    records: list[EventRecord]
    new_offset: int
    next_seq: int
    line_count: int


def file_header_sha(path: Path, nbytes: int = HEADER_HASH_BYTES) -> str:
    """Compute SHA-256 of the first *nbytes* of *path* to detect truncation/rewrites."""
    if nbytes <= 0:
        return hashlib.sha256(b"").hexdigest()
    with path.open("rb") as f:
        return hashlib.sha256(f.read(nbytes)).hexdigest()


def _check_checkpoint_prefix(
    path: Path,
    existing_cp: ImportCheckpoint | None,
    file_size: int,
) -> tuple[bool, str]:
    """Verify the previously checkpointed prefix `[0 : min(byte_offset, HEADER_HASH_BYTES)]` is intact."""
    if existing_cp is None or existing_cp.byte_offset <= 0 or file_size < existing_cp.byte_offset:
        return False, ""
    prev_prefix_sha = file_header_sha(path, min(existing_cp.byte_offset, HEADER_HASH_BYTES))
    return existing_cp.header_sha == prev_prefix_sha, prev_prefix_sha


def _compute_header_sha(
    path: Path,
    *,
    offset: int,
    prev_prefix_sha: str,
    reused_prefix: bool,
    prev_offset: int,
) -> str:
    if reused_prefix and prev_offset >= HEADER_HASH_BYTES and prev_prefix_sha:
        return prev_prefix_sha
    return file_header_sha(path, min(offset, HEADER_HASH_BYTES))


def _tail_jsonl_file(
    path: Path,
    *,
    parser: JsonlSessionParser,
    start_offset: int,
    next_seq: int,
    line_count: int,
) -> _TailResult:
    """Read complete JSONL objects starting at *start_offset*, stopping before an incomplete trailing line."""
    records: list[EventRecord] = []
    new_offset = start_offset
    with path.open("rb") as f:
        if start_offset > 0:
            f.seek(start_offset)
        while True:
            raw_line = f.readline()
            if not raw_line:
                break
            ended_nl = raw_line.endswith(b"\n")
            text_line = raw_line.decode("utf-8", errors="replace").strip()
            if not text_line:
                if ended_nl:
                    new_offset = f.tell()
                    line_count += 1
                continue
            try:
                obj = json.loads(text_line)
            except ValueError:
                if ended_nl:
                    # Skip a corrupt completed line so future runs don't stall on it.
                    new_offset = f.tell()
                    line_count += 1
                    continue
                # Incomplete trailing line from a live writer: stop before it and retry next run.
                break
            new_offset = f.tell()
            line_count += 1
            if not isinstance(obj, dict):
                continue
            step_records = parser.feed(obj, next_seq)
            if parser.is_wrapper:
                records = []
                break
            if step_records:
                records.extend(step_records)
                next_seq += len(step_records)
    return _TailResult(records=records, new_offset=new_offset, next_seq=next_seq, line_count=line_count)


def _save_wrapper_checkpoint(
    store: MemoryStore,
    cand: SessionCandidate,
    st: os.stat_result,
    *,
    header_sha: str,
    line_count: int = 0,
    next_seq: int = 0,
    dry_run: bool,
) -> None:
    if dry_run:
        return
    store.set_checkpoint(
        str(cand.path),
        source=cand.source,
        session_id=cand.session_id,
        mtime_ns=st.st_mtime_ns,
        file_size=st.st_size,
        byte_offset=st.st_size,
        line_count=line_count,
        header_sha=header_sha,
        next_seq=next_seq,
        skipped=True,
    )


def _import_one_candidate(
    store: MemoryStore,
    cand: SessionCandidate,
    *,
    parser_factory: ParserFactory,
    summary: ImportSummary,
    dry_run: bool,
    force: bool,
) -> None:
    st = cand.path.stat()
    existing_cp = store.get_checkpoint(str(cand.path))
    cp = None if force else existing_cp

    # Fast-path: file metadata unchanged since last checkpoint (avoids even opening the file).
    if cp is not None and cp.mtime_ns == st.st_mtime_ns and cp.file_size == st.st_size:
        if cp.skipped or cand.skip_as_wrapper:
            summary.sessions_skipped_btr_wrapper += 1
        else:
            summary.sessions_skipped_unchanged += 1
        return

    # Early wrapper skip (from DB metadata or known btr provider_session_ids) + checkpoint caching.
    if cand.skip_as_wrapper:
        hdr_sha = file_header_sha(cand.path, min(st.st_size, HEADER_HASH_BYTES))
        _save_wrapper_checkpoint(store, cand, st, header_sha=hdr_sha, dry_run=dry_run)
        summary.sessions_skipped_btr_wrapper += 1
        return

    prefix_matches, prev_prefix_sha = _check_checkpoint_prefix(cand.path, existing_cp, st.st_size)

    # Previously detected wrapper file that grew: previous prefix still matches -> stay skipped without re-parsing.
    if cp is not None and cp.skipped and prefix_matches:
        new_hdr_sha = _compute_header_sha(
            cand.path,
            offset=st.st_size,
            prev_prefix_sha=prev_prefix_sha,
            reused_prefix=True,
            prev_offset=cp.byte_offset,
        )
        _save_wrapper_checkpoint(
            store,
            cand,
            st,
            header_sha=new_hdr_sha,
            line_count=cp.line_count,
            next_seq=cp.next_seq,
            dry_run=dry_run,
        )
        summary.sessions_skipped_btr_wrapper += 1
        return

    can_resume = cp is not None and not cp.skipped and prefix_matches
    start_offset = cp.byte_offset if can_resume and cp is not None else 0
    next_seq = cp.next_seq if can_resume and cp is not None else 0
    line_count = cp.line_count if can_resume and cp is not None else 0

    parser = parser_factory(cand, resuming=can_resume)
    tail = _tail_jsonl_file(
        cand.path,
        parser=parser,
        start_offset=start_offset,
        next_seq=next_seq,
        line_count=line_count,
    )

    if parser.is_wrapper:
        if not dry_run:
            wrap_hdr_sha = file_header_sha(cand.path, min(st.st_size, HEADER_HASH_BYTES))
            _save_wrapper_checkpoint(
                store,
                cand,
                st,
                header_sha=wrap_hdr_sha,
                line_count=tail.line_count,
                next_seq=tail.next_seq,
                dry_run=False,
            )
        summary.sessions_skipped_btr_wrapper += 1
        return

    if not tail.records:
        if can_resume:
            if not dry_run:
                new_hdr_sha = _compute_header_sha(
                    cand.path,
                    offset=tail.new_offset,
                    prev_prefix_sha=prev_prefix_sha,
                    reused_prefix=True,
                    prev_offset=start_offset,
                )
                store.set_checkpoint(
                    str(cand.path),
                    source=cand.source,
                    session_id=cand.session_id,
                    mtime_ns=st.st_mtime_ns,
                    file_size=st.st_size,
                    byte_offset=tail.new_offset,
                    line_count=tail.line_count,
                    header_sha=new_hdr_sha,
                    next_seq=tail.next_seq,
                    skipped=False,
                )
            summary.sessions_skipped_unchanged += 1
        return

    if dry_run:
        summary.sessions_imported += 1
        summary.events_inserted += len(tail.records)
        return

    new_hdr_sha = _compute_header_sha(
        cand.path,
        offset=tail.new_offset,
        prev_prefix_sha=prev_prefix_sha,
        reused_prefix=can_resume,
        prev_offset=start_offset,
    )
    meta = parser.build_session_meta()
    store.upsert_session(
        cand.session_id,
        source=cand.source,
        cwd=meta.cwd,
        title=meta.title,
        model=meta.model,
        parent_id=meta.parent_id,
        started_at=meta.started_at,
        updated_at=meta.updated_at,
        meta=meta.meta,
    )
    is_rewrite = existing_cp is not None and not existing_cp.skipped and not prefix_matches
    if is_rewrite:
        inserted = store.replace_session_events(cand.source, cand.session_id, tail.records)
    else:
        inserted = store.append_events_batch(tail.records)
    store.set_checkpoint(
        str(cand.path),
        source=cand.source,
        session_id=cand.session_id,
        mtime_ns=st.st_mtime_ns,
        file_size=st.st_size,
        byte_offset=tail.new_offset,
        line_count=tail.line_count,
        header_sha=new_hdr_sha,
        next_seq=tail.next_seq,
        skipped=False,
    )
    summary.sessions_imported += 1
    summary.events_inserted += inserted


def import_jsonl_sessions(
    store: MemoryStore,
    *,
    candidates: Iterable[SessionCandidate],
    parser_factory: ParserFactory,
    summary: ImportSummary,
    dry_run: bool = False,
    force: bool = False,
) -> ImportSummary:
    """Incrementally import discovered JSONL transcript files using byte-offset checkpoints."""
    for cand in candidates:
        summary.sessions_seen += 1
        try:
            _import_one_candidate(
                store,
                cand,
                parser_factory=parser_factory,
                summary=summary,
                dry_run=dry_run,
                force=force,
            )
        except OSError as exc:
            summary.errors.append(f"{cand.path}: {exc}")
    return summary
