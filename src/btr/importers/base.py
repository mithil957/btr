"""Shared byte-offset incremental JSONL importer runner for external harness transcripts."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..memory import MemoryStore
from ..types import EventRecord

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


def file_header_sha(path: Path, nbytes: int = HEADER_HASH_BYTES) -> str:
    """Compute SHA-256 of the first *nbytes* of *path* to detect truncation/rewrites."""
    if nbytes <= 0:
        return hashlib.sha256(b"").hexdigest()
    with path.open("rb") as f:
        return hashlib.sha256(f.read(nbytes)).hexdigest()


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
            st = cand.path.stat()
        except OSError as exc:
            summary.errors.append(f"{cand.path}: {exc}")
            continue

        existing_cp = store.get_checkpoint(str(cand.path))
        cp = None if force else existing_cp

        # Fast-path: file metadata unchanged since last checkpoint (avoids even opening the file).
        if cp is not None and cp.mtime_ns == st.st_mtime_ns and cp.file_size == st.st_size:
            if cp.skipped or cand.skip_as_wrapper:
                summary.sessions_skipped_btr_wrapper += 1
            else:
                summary.sessions_skipped_unchanged += 1
            continue

        # Early wrapper skip (from DB metadata or known btr provider_session_ids) + checkpoint caching.
        if cand.skip_as_wrapper:
            try:
                hdr_sha = file_header_sha(cand.path, min(st.st_size, HEADER_HASH_BYTES))
            except OSError as exc:
                summary.errors.append(f"{cand.path}: {exc}")
                continue
            if not dry_run:
                store.set_checkpoint(
                    str(cand.path),
                    source=cand.source,
                    session_id=cand.session_id,
                    mtime_ns=st.st_mtime_ns,
                    file_size=st.st_size,
                    byte_offset=st.st_size,
                    header_sha=hdr_sha,
                    skipped=True,
                )
            summary.sessions_skipped_btr_wrapper += 1
            continue

        # Verify the previously checkpointed prefix [0 : min(existing_cp.byte_offset, HEADER_HASH_BYTES)] is intact.
        # Invariant: stored `header_sha` always hashes `min(byte_offset, HEADER_HASH_BYTES)` bytes so files
        # starting under 4 KB (and files with incomplete trailing lines) resume incrementally as they grow.
        prefix_matches = False
        prev_prefix_sha = ""
        if existing_cp is not None and existing_cp.byte_offset > 0 and st.st_size >= existing_cp.byte_offset:
            try:
                prev_prefix_sha = file_header_sha(cand.path, min(existing_cp.byte_offset, HEADER_HASH_BYTES))
            except OSError as exc:
                summary.errors.append(f"{cand.path}: {exc}")
                continue
            prefix_matches = existing_cp.header_sha == prev_prefix_sha

        # Previously detected wrapper file that grew: previous prefix still matches -> stay skipped without re-parsing.
        if cp is not None and cp.skipped and prefix_matches:
            try:
                new_hdr_sha = (
                    prev_prefix_sha
                    if cp.byte_offset >= HEADER_HASH_BYTES
                    else file_header_sha(cand.path, min(st.st_size, HEADER_HASH_BYTES))
                )
            except OSError as exc:
                summary.errors.append(f"{cand.path}: {exc}")
                continue
            if not dry_run:
                store.set_checkpoint(
                    str(cand.path),
                    source=cand.source,
                    session_id=cand.session_id,
                    mtime_ns=st.st_mtime_ns,
                    file_size=st.st_size,
                    byte_offset=st.st_size,
                    line_count=cp.line_count,
                    header_sha=new_hdr_sha,
                    next_seq=cp.next_seq,
                    skipped=True,
                )
            summary.sessions_skipped_btr_wrapper += 1
            continue

        can_resume = cp is not None and not cp.skipped and prefix_matches
        start_offset = cp.byte_offset if can_resume and cp is not None else 0
        next_seq = cp.next_seq if can_resume and cp is not None else 0
        line_count = cp.line_count if can_resume and cp is not None else 0

        parser = parser_factory(cand, resuming=can_resume)
        records: list[EventRecord] = []
        new_offset = start_offset

        try:
            with cand.path.open("rb") as f:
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
        except OSError as exc:
            summary.errors.append(f"{cand.path}: {exc}")
            continue

        if parser.is_wrapper:
            if not dry_run:
                try:
                    wrap_hdr_sha = file_header_sha(cand.path, min(st.st_size, HEADER_HASH_BYTES))
                except OSError as exc:
                    summary.errors.append(f"{cand.path}: {exc}")
                    continue
                store.set_checkpoint(
                    str(cand.path),
                    source=cand.source,
                    session_id=cand.session_id,
                    mtime_ns=st.st_mtime_ns,
                    file_size=st.st_size,
                    byte_offset=st.st_size,
                    line_count=line_count,
                    header_sha=wrap_hdr_sha,
                    next_seq=next_seq,
                    skipped=True,
                )
            summary.sessions_skipped_btr_wrapper += 1
            continue

        if not records:
            if can_resume:
                if not dry_run:
                    try:
                        new_hdr_sha = (
                            prev_prefix_sha
                            if start_offset >= HEADER_HASH_BYTES
                            else file_header_sha(cand.path, min(new_offset, HEADER_HASH_BYTES))
                        )
                    except OSError as exc:
                        summary.errors.append(f"{cand.path}: {exc}")
                        continue
                    store.set_checkpoint(
                        str(cand.path),
                        source=cand.source,
                        session_id=cand.session_id,
                        mtime_ns=st.st_mtime_ns,
                        file_size=st.st_size,
                        byte_offset=new_offset,
                        line_count=line_count,
                        header_sha=new_hdr_sha,
                        next_seq=next_seq,
                        skipped=False,
                    )
                summary.sessions_skipped_unchanged += 1
            continue

        if dry_run:
            summary.sessions_imported += 1
            summary.events_inserted += len(records)
            continue

        try:
            new_hdr_sha = (
                prev_prefix_sha
                if can_resume and start_offset >= HEADER_HASH_BYTES
                else file_header_sha(cand.path, min(new_offset, HEADER_HASH_BYTES))
            )
        except OSError as exc:
            summary.errors.append(f"{cand.path}: {exc}")
            continue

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
            inserted = store.replace_session_events(cand.source, cand.session_id, records)
        else:
            inserted = store.append_events_batch(records)
        store.set_checkpoint(
            str(cand.path),
            source=cand.source,
            session_id=cand.session_id,
            mtime_ns=st.st_mtime_ns,
            file_size=st.st_size,
            byte_offset=new_offset,
            line_count=line_count,
            header_sha=new_hdr_sha,
            next_seq=next_seq,
            skipped=False,
        )
        summary.sessions_imported += 1
        summary.events_inserted += inserted

    return summary
