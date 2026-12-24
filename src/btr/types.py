"""Core immutable domain types and enums shared across `btr`."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Self


class ProviderKind(StrEnum):
    AUTO = "auto"
    AGY = "agy"
    COPILOT = "copilot"
    GEMINI = "gemini"
    META = "meta"
    DEEPSEEK = "deepseek"
    MIMO = "mimo"
    OPENAI = "openai"


class ShellKind(StrEnum):
    AUTO = "auto"
    BASH = "bash"
    PWSH = "pwsh"
    POWERSHELL = "powershell"


class ReasoningEffort(StrEnum):
    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class SessionStatus(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    INTERRUPTED = "interrupted"
    ERROR = "error"
    STOPPED_MAX_TURNS = "stopped_max_turns"


class EventType(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    THINKING = "thinking"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    HARNESS_NOTE = "harness_note"
    TRANSCRIPT_EDIT = "transcript_edit"
    REWIND = "rewind"
    SESSION_FORK = "session_fork"
    SESSION_MERGE = "session_merge"
    SYSTEM = "system"
    CHECKPOINT = "checkpoint"
    ERROR = "error"


@dataclass(slots=True, frozen=True)
class Usage:
    """Single-turn or cumulative token usage reported by a provider."""

    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    context_tokens: int = 0


@dataclass(slots=True, frozen=True)
class ToolCall:
    """A shell tool invocation emitted by the model."""

    id: str
    name: str
    command: str
    description: str
    timeout_s: int | None = None
    thought_signature: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "command": self.command,
            "description": self.description,
        }
        if self.timeout_s is not None:
            d["timeout_s"] = self.timeout_s
        if self.thought_signature:
            d["thought_signature"] = self.thought_signature
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        raw_t = data.get("timeout_s")
        timeout_s: int | None
        if raw_t is None:
            timeout_s = None
        elif isinstance(raw_t, bool) or not isinstance(raw_t, int):
            raise ValueError(f"tool_call.timeout_s must be an integer, got {type(raw_t).__name__}")
        else:
            timeout_s = raw_t
        raw_sig = data.get("thought_signature")
        if raw_sig is None:
            thought_sig = ""
        elif not isinstance(raw_sig, str):
            raise ValueError(f"tool_call.thought_signature must be a string, got {type(raw_sig).__name__}")
        else:
            thought_sig = raw_sig
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or "shell"),
            command=str(data.get("command") or ""),
            description=str(data.get("description") or ""),
            timeout_s=timeout_s,
            thought_signature=thought_sig,
        )


@dataclass(slots=True, frozen=True)
class TurnResult:
    """Parsed model turn output returned by a `Provider`."""

    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    thoughts: str = ""
    model: str = ""
    provider_session_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class ShellContextPaths:
    """Shell-visible paths advertised in `[SESSION CONTEXT]` (mapped by containerized shells)."""

    workdir: str
    session_dir: str
    transcript_path: str
    memory_db: str


@dataclass(slots=True, frozen=True)
class ShellResult:
    """Result of executing a single shell command with spillover truncation metadata."""

    exit_code: int
    duration_s: float
    killed: bool
    output_path: str
    shown_output: str
    full_text: str
    full_chars: int


@dataclass(slots=True, frozen=True, kw_only=True)
class UserItem:
    id: str
    content: str
    role: Literal["user"] = "user"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "role": self.role, "content": self.content}


@dataclass(slots=True, frozen=True, kw_only=True)
class AssistantItem:
    id: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    role: Literal["assistant"] = "assistant"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        return d


ALLOWED_ATTACHMENT_MIME_TYPES: frozenset[str] = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "application/pdf",
    }
)


@dataclass(slots=True, frozen=True, kw_only=True)
class Attachment:
    """A multimodal image/PDF attachment linked to a `ToolResultItem` via `view <path>`."""

    path: str
    mime_type: str
    size_bytes: int = 0
    width: int | None = None
    height: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "path": self.path,
            "mime_type": self.mime_type,
        }
        if self.size_bytes > 0:
            d["size_bytes"] = self.size_bytes
        if self.width is not None:
            d["width"] = self.width
        if self.height is not None:
            d["height"] = self.height
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        raw_path = data.get("path")
        raw_mime = data.get("mime_type")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("attachment.path must be a non-empty string")
        if not isinstance(raw_mime, str) or not raw_mime.strip():
            raise ValueError("attachment.mime_type must be a non-empty string")
        norm_mime = raw_mime.strip().lower()
        if norm_mime not in ALLOWED_ATTACHMENT_MIME_TYPES:
            raise ValueError(f"unsupported attachment.mime_type {raw_mime!r}")
        raw_size = data.get("size_bytes", 0)
        if isinstance(raw_size, bool) or not isinstance(raw_size, int) or raw_size < 0:
            raise ValueError(f"attachment.size_bytes must be a non-negative int, got {raw_size!r}")
        raw_w = data.get("width")
        raw_h = data.get("height")
        if raw_w is not None and (isinstance(raw_w, bool) or not isinstance(raw_w, int) or raw_w < 0):
            raise ValueError(f"attachment.width must be a non-negative int, got {raw_w!r}")
        if raw_h is not None and (isinstance(raw_h, bool) or not isinstance(raw_h, int) or raw_h < 0):
            raise ValueError(f"attachment.height must be a non-negative int, got {raw_h!r}")
        return cls(
            path=raw_path,
            mime_type=norm_mime,
            size_bytes=raw_size,
            width=raw_w,
            height=raw_h,
        )


@dataclass(slots=True, frozen=True, kw_only=True)
class ToolResultItem:
    id: str
    call_id: str
    command: str = ""
    exit_code: int = 0
    output: str = ""
    output_path: str = ""
    attachments: tuple[Attachment, ...] = ()
    role: Literal["tool"] = "tool"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "role": self.role,
            "call_id": self.call_id,
            "command": self.command,
            "exit_code": self.exit_code,
            "output": self.output,
        }
        if self.output_path:
            d["output_path"] = self.output_path
        if self.attachments:
            d["attachments"] = [a.to_dict() for a in self.attachments]
        return d


@dataclass(slots=True, frozen=True, kw_only=True)
class HarnessNote:
    id: str
    content: str
    role: Literal["harness"] = "harness"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "role": self.role, "content": self.content}


@dataclass(slots=True, frozen=True, kw_only=True)
class CustomItem:
    """Arbitrary model-written transcript object with a valid non-empty custom `role` (e.g. `summary`)."""

    role: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.role or not self.role.strip():
            raise ValueError("CustomItem.role must be a non-empty string")

    @property
    def content(self) -> str | None:
        raw = self.data.get("content")
        return raw if isinstance(raw, str) else None

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.data)
        out["role"] = self.role
        return out


type TranscriptItem = UserItem | AssistantItem | ToolResultItem | HarnessNote | CustomItem


@dataclass(slots=True, frozen=True, kw_only=True)
class EventRecord:
    """Normalized row stored in SQLite `events` (replaces positional 8-tuples)."""

    session_id: str
    seq: int
    ts: str
    source: str
    event_type: EventType | str
    role: str = ""
    content: str = ""
    payload_json: str = "{}"

    def to_row(self) -> tuple[str, int, str, str, str, str, str, str]:
        return (
            self.session_id,
            self.seq,
            self.ts,
            self.source,
            str(self.event_type),
            self.role,
            self.content,
            self.payload_json,
        )


@dataclass(slots=True, frozen=True, kw_only=True)
class MergeCursor:
    """Incremental merge bookmark recording how far a branch has been folded into a target session."""

    branch_session_id: str
    mode: str
    last_merged_item_id: str = ""
    last_merged_index: int = 0
    merged_items: int = 0
    merged_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_session_id": self.branch_session_id,
            "mode": self.mode,
            "last_merged_item_id": self.last_merged_item_id,
            "last_merged_index": self.last_merged_index,
            "merged_items": self.merged_items,
            "merged_at": self.merged_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        branch_id = str(data.get("branch_session_id") or "").strip()
        if not branch_id:
            raise ValueError("MergeCursor requires a non-empty branch_session_id")
        raw_idx = data.get("last_merged_index", 0)
        idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and raw_idx >= 0 else 0
        raw_cnt = data.get("merged_items", 0)
        cnt = raw_cnt if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) and raw_cnt >= 0 else 0
        return cls(
            branch_session_id=branch_id,
            mode=str(data.get("mode") or "squash"),
            last_merged_item_id=str(data.get("last_merged_item_id") or ""),
            last_merged_index=idx,
            merged_items=cnt,
            merged_at=str(data.get("merged_at") or ""),
        )


@dataclass(slots=True, frozen=True, kw_only=True)
class ForkBoundary:
    """Virtual fork-point marker projected for providers so forked sessions reuse ancestor prompt caches."""

    item_index: int
    parent_id: str
    session_id: str
    workdir: str = ""
    shell: str = ""
    git_branch: str = ""
    worktree_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "item_index": self.item_index,
            "parent_id": self.parent_id,
            "session_id": self.session_id,
        }
        if self.workdir:
            d["workdir"] = self.workdir
        if self.shell:
            d["shell"] = self.shell
        if self.git_branch:
            d["git_branch"] = self.git_branch
        if self.worktree_path:
            d["worktree_path"] = self.worktree_path
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        raw_idx = data.get("item_index")
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or raw_idx < 0:
            raise ValueError("ForkBoundary requires non-negative integer item_index")
        sid = str(data.get("session_id") or "").strip()
        pid = str(data.get("parent_id") or "").strip()
        if not sid or not pid:
            raise ValueError("ForkBoundary requires non-empty parent_id and session_id")
        return cls(
            item_index=raw_idx,
            parent_id=pid,
            session_id=sid,
            workdir=str(data.get("workdir") or ""),
            shell=str(data.get("shell") or ""),
            git_branch=str(data.get("git_branch") or ""),
            worktree_path=str(data.get("worktree_path") or ""),
        )


@dataclass(slots=True, frozen=True, kw_only=True)
class SessionMeta:
    """Persisted metadata stored in `<session_dir>/.state/meta.json`."""

    session_id: str
    workdir: str
    parent_id: str = ""
    fork_item_index: int | None = None
    fork_anchor_ids: tuple[str, ...] = ()
    cache_origin_session_id: str = ""
    cache_origin_workdir: str = ""
    cache_origin_shell: str = ""
    fork_boundaries: tuple[ForkBoundary, ...] = ()
    merged_branches: tuple[MergeCursor, ...] = ()
    worktree_path: str = ""
    worktree_repo_root: str = ""
    git_branch: str = ""
    git_base_commit: str = ""
    title: str = ""
    provider: str = ""
    shell: str = ""
    model: str = ""
    t0: float = 0.0
    elapsed_s: float = 0.0
    turn: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    transcript_edits: int = 0
    last_context_tokens: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    status: SessionStatus = SessionStatus.IDLE
    provider_session_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "session_id": self.session_id,
            "parent_id": self.parent_id,
            "title": self.title,
            "workdir": self.workdir,
            "provider": self.provider,
            "shell": self.shell,
            "model": self.model,
            "t0": self.t0,
            "elapsed_s": self.elapsed_s,
            "turn": self.turn,
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "transcript_edits": self.transcript_edits,
            "last_context_tokens": self.last_context_tokens,
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "status": str(self.status),
            "provider_session_ids": list(self.provider_session_ids),
        }
        if self.fork_item_index is not None:
            d["fork_item_index"] = self.fork_item_index
        if self.fork_anchor_ids:
            d["fork_anchor_ids"] = list(self.fork_anchor_ids)
        if self.cache_origin_session_id:
            d["cache_origin_session_id"] = self.cache_origin_session_id
        if self.cache_origin_workdir:
            d["cache_origin_workdir"] = self.cache_origin_workdir
        if self.cache_origin_shell:
            d["cache_origin_shell"] = self.cache_origin_shell
        if self.fork_boundaries:
            d["fork_boundaries"] = [b.to_dict() for b in self.fork_boundaries]
        if self.merged_branches:
            d["merged_branches"] = [c.to_dict() for c in self.merged_branches]
        if self.worktree_path:
            d["worktree_path"] = self.worktree_path
        if self.worktree_repo_root:
            d["worktree_repo_root"] = self.worktree_repo_root
        if self.git_branch:
            d["git_branch"] = self.git_branch
        if self.git_base_commit:
            d["git_base_commit"] = self.git_base_commit
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        raw_status = str(data.get("status") or SessionStatus.IDLE)
        try:
            status = SessionStatus(raw_status)
        except ValueError:
            status = SessionStatus.IDLE
        raw_pids = data.get("provider_session_ids") or ()
        pids = tuple(str(x) for x in raw_pids if x) if isinstance(raw_pids, (list, tuple)) else ()
        raw_fork_idx = data.get("fork_item_index")
        fork_idx = (
            raw_fork_idx
            if isinstance(raw_fork_idx, int) and not isinstance(raw_fork_idx, bool) and raw_fork_idx >= 0
            else None
        )
        raw_anchors = data.get("fork_anchor_ids") or ()
        anchors = (
            tuple(str(x) for x in raw_anchors if isinstance(x, str) and x)
            if isinstance(raw_anchors, (list, tuple))
            else ()
        )
        raw_cursors = data.get("merged_branches") or ()
        cursors: list[MergeCursor] = []
        if isinstance(raw_cursors, (list, tuple)):
            for raw_c in raw_cursors:
                if isinstance(raw_c, Mapping):
                    try:
                        cursors.append(MergeCursor.from_dict(raw_c))
                    except ValueError:
                        continue
        raw_bounds = data.get("fork_boundaries") or ()
        boundaries: list[ForkBoundary] = []
        if isinstance(raw_bounds, (list, tuple)):
            for raw_b in raw_bounds:
                if isinstance(raw_b, Mapping):
                    try:
                        boundaries.append(ForkBoundary.from_dict(raw_b))
                    except ValueError:
                        continue
        return cls(
            session_id=str(data.get("session_id") or ""),
            workdir=str(data.get("workdir") or ""),
            parent_id=str(data.get("parent_id") or ""),
            fork_item_index=fork_idx,
            fork_anchor_ids=anchors,
            cache_origin_session_id=str(data.get("cache_origin_session_id") or ""),
            cache_origin_workdir=str(data.get("cache_origin_workdir") or ""),
            cache_origin_shell=str(data.get("cache_origin_shell") or ""),
            fork_boundaries=tuple(boundaries),
            merged_branches=tuple(cursors),
            worktree_path=str(data.get("worktree_path") or ""),
            worktree_repo_root=str(data.get("worktree_repo_root") or ""),
            git_branch=str(data.get("git_branch") or ""),
            git_base_commit=str(data.get("git_base_commit") or ""),
            title=str(data.get("title") or ""),
            provider=str(data.get("provider") or ""),
            shell=str(data.get("shell") or ""),
            model=str(data.get("model") or ""),
            t0=float(data.get("t0") or 0.0),
            elapsed_s=float(data.get("elapsed_s") or 0.0),
            turn=int(data.get("turn") or 0),
            model_calls=int(data.get("model_calls") or 0),
            tool_calls=int(data.get("tool_calls") or 0),
            transcript_edits=int(data.get("transcript_edits") or 0),
            last_context_tokens=int(data.get("last_context_tokens") or 0),
            input_tokens=int(data.get("input_tokens") or 0),
            cached_tokens=int(data.get("cached_tokens") or 0),
            output_tokens=int(data.get("output_tokens") or 0),
            thinking_tokens=int(data.get("thinking_tokens") or 0),
            status=status,
            provider_session_ids=pids,
        )
