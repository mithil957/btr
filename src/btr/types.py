"""Core immutable domain types and Pydantic v2 validated schemas shared across `btr`."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, TypeAdapter, field_validator
from pydantic.dataclasses import dataclass as pdataclass

_PDC_CFG = ConfigDict(extra="ignore", arbitrary_types_allowed=True)
ALLOWED_ATTACHMENT_MIME_TYPES: frozenset[str] = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"})


class ProviderKind(StrEnum):
    AUTO = "auto"
    AGY = "agy"
    ANTHROPIC = "anthropic"
    COPILOT = "copilot"
    GEMINI = "gemini"
    META = "meta"
    DEEPSEEK = "deepseek"
    MIMO = "mimo"
    OPENAI = "openai"


class SandboxMode(StrEnum):
    NONE = "none"
    WORKSPACE_RW = "workspace-rw"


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
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    context_tokens: int = 0


@pdataclass(frozen=True, config=_PDC_CFG)
class ToolCall:
    id: str = ""
    name: str = "shell"
    command: str = ""
    description: str = ""
    timeout_s: StrictInt | None = None
    thought_signature: StrictStr = ""

    @field_validator("id", "command", "description", mode="before")
    @classmethod
    def _coerce_str(cls, v: Any) -> str:
        return "" if v is None else str(v)

    @field_validator("name", mode="before")
    @classmethod
    def _coerce_name(cls, v: Any) -> str:
        return str(v) if v else "shell"

    @field_validator("thought_signature", mode="before")
    @classmethod
    def _default_sig(cls, v: Any) -> Any:
        return "" if v is None else v

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "command": self.command, "description": self.description,
            **({"timeout_s": self.timeout_s} if self.timeout_s is not None else {}),
            **({"thought_signature": self.thought_signature} if self.thought_signature else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCall:
        return _TOOL_CALL_ADAPTER.validate_python(dict(data))


@dataclass(slots=True, frozen=True)
class TurnResult:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    thoughts: str = ""
    model: str = ""
    provider_session_id: str = ""
    finish_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class ShellContextPaths:
    workdir: str
    session_dir: str
    transcript_path: str
    memory_db: str


@dataclass(slots=True, frozen=True)
class ShellResult:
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
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    role: Literal["assistant"] = "assistant"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "role": self.role, "content": self.content, **({"tool_calls": [tc.to_dict() for tc in self.tool_calls]} if self.tool_calls else {})}


class _AttachmentSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: StrictStr
    mime_type: StrictStr
    size_bytes: StrictInt = Field(default=0, ge=0)
    width: StrictInt | None = Field(default=None, ge=0)
    height: StrictInt | None = Field(default=None, ge=0)

    @field_validator("path")
    @classmethod
    def _non_empty_path(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("attachment.path must be a non-empty string")
        return v

    @field_validator("mime_type")
    @classmethod
    def _valid_mime(cls, v: str) -> str:
        norm = v.strip().lower()
        if norm not in ALLOWED_ATTACHMENT_MIME_TYPES:
            raise ValueError(f"unsupported attachment.mime_type {v!r}")
        return norm


@dataclass(slots=True, frozen=True, kw_only=True)
class Attachment:
    path: str
    mime_type: str
    size_bytes: int = 0
    width: int | None = None
    height: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "mime_type": self.mime_type,
            **({"size_bytes": self.size_bytes} if self.size_bytes > 0 else {}),
            **({"width": self.width} if self.width is not None else {}),
            **({"height": self.height} if self.height is not None else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Attachment:
        v = _AttachmentSchema.model_validate(dict(data))
        return cls(path=v.path, mime_type=v.mime_type, size_bytes=v.size_bytes, width=v.width, height=v.height)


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
        return {
            "id": self.id, "role": self.role, "call_id": self.call_id, "command": self.command, "exit_code": self.exit_code, "output": self.output,
            **({"output_path": self.output_path} if self.output_path else {}),
            **({"attachments": [a.to_dict() for a in self.attachments]} if self.attachments else {}),
        }


@dataclass(slots=True, frozen=True, kw_only=True)
class HarnessNote:
    id: str
    content: str
    role: Literal["harness"] = "harness"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "role": self.role, "content": self.content}


@dataclass(slots=True, frozen=True, kw_only=True)
class CustomItem:
    role: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.role or not self.role.strip():
            raise ValueError("CustomItem.role must be a non-empty string")

    @property
    def id(self) -> str:
        return raw.strip() if isinstance(raw := self.data.get("id"), str) else ""

    @property
    def content(self) -> str | None:
        return raw if isinstance(raw := self.data.get("content"), str) else None

    def to_dict(self) -> dict[str, Any]:
        return {**dict(self.data), "role": self.role}


type TranscriptItem = UserItem | AssistantItem | ToolResultItem | HarnessNote | CustomItem


@dataclass(slots=True, frozen=True, kw_only=True)
class EventRecord:
    session_id: str
    seq: int
    ts: str
    source: str
    event_type: EventType | str
    role: str = ""
    content: str = ""
    payload_json: str = "{}"

    def to_row(self) -> tuple[str, int, str, str, str, str, str, str]:
        return (self.session_id, self.seq, self.ts, self.source, str(self.event_type), self.role, self.content, self.payload_json)


def _safe_nonneg_int(v: Any) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


@pdataclass(frozen=True, kw_only=True, config=_PDC_CFG)
class MergeCursor:
    branch_session_id: str
    mode: str = "squash"
    last_merged_item_id: str = ""
    last_merged_index: int = 0
    merged_items: int = 0
    merged_at: str = ""
    last_applied_tree: str = ""

    @field_validator("branch_session_id", mode="before")
    @classmethod
    def _req_branch(cls, v: Any) -> str:
        if not (s := str(v or "").strip()):
            raise ValueError("MergeCursor requires a non-empty branch_session_id")
        return s

    @field_validator("mode", mode="before")
    @classmethod
    def _def_mode(cls, v: Any) -> str:
        return str(v or "squash")

    @field_validator("last_merged_item_id", "merged_at", "last_applied_tree", mode="before")
    @classmethod
    def _def_str(cls, v: Any) -> str:
        return str(v or "")

    @field_validator("last_merged_index", "merged_items", mode="before")
    @classmethod
    def _def_nonneg(cls, v: Any) -> int:
        return _safe_nonneg_int(v)

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_session_id": self.branch_session_id, "mode": self.mode, "last_merged_item_id": self.last_merged_item_id,
            "last_merged_index": self.last_merged_index, "merged_items": self.merged_items, "merged_at": self.merged_at,
            **({"last_applied_tree": self.last_applied_tree} if self.last_applied_tree else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MergeCursor:
        return _MERGE_CURSOR_ADAPTER.validate_python(dict(data))


@pdataclass(frozen=True, kw_only=True, config=_PDC_CFG)
class ForkBoundary:
    item_index: StrictInt = Field(ge=0)
    parent_id: str
    session_id: str
    workdir: str = ""
    shell: str = ""
    git_branch: str = ""
    worktree_path: str = ""
    prefix_sha: str = ""

    @field_validator("parent_id", "session_id", mode="before")
    @classmethod
    def _req_ids(cls, v: Any) -> str:
        if not (s := str(v or "").strip()):
            raise ValueError("ForkBoundary requires non-empty parent_id and session_id")
        return s

    @field_validator("workdir", "shell", "git_branch", "worktree_path", "prefix_sha", mode="before")
    @classmethod
    def _opt_str(cls, v: Any) -> str:
        return str(v or "")

    def to_dict(self) -> dict[str, Any]:
        return {"item_index": self.item_index, "parent_id": self.parent_id, "session_id": self.session_id, **{k: v for k in ("workdir", "shell", "git_branch", "worktree_path", "prefix_sha") if (v := getattr(self, k))}}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ForkBoundary:
        return _FORK_BOUNDARY_ADAPTER.validate_python(dict(data))


def _coerce_model_tuple(v: Any, cls: Any) -> tuple[Any, ...]:
    if not isinstance(v, (list, tuple)):
        return ()
    out: list[Any] = []
    for item in v:
        if isinstance(item, cls):
            out.append(item)
        elif isinstance(item, Mapping):
            try:
                out.append(cls.from_dict(item))
            except ValueError:
                continue
    return tuple(out)


@pdataclass(frozen=True, kw_only=True, config=_PDC_CFG)
class SessionMeta:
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
    git_base_tree: str = ""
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

    @field_validator("status", mode="before")
    @classmethod
    def _coerce_status(cls, v: Any) -> SessionStatus:
        try:
            return v if isinstance(v, SessionStatus) else SessionStatus(str(v or SessionStatus.IDLE))
        except ValueError:
            return SessionStatus.IDLE

    @field_validator("fork_item_index", mode="before")
    @classmethod
    def _coerce_fork_idx(cls, v: Any) -> int | None:
        return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None

    @field_validator("fork_anchor_ids", "provider_session_ids", mode="before")
    @classmethod
    def _coerce_str_tuple(cls, v: Any) -> tuple[str, ...]:
        return tuple(str(x) for x in v if isinstance(x, str) and x) if isinstance(v, (list, tuple)) else ()

    @field_validator("fork_boundaries", mode="before")
    @classmethod
    def _coerce_bounds(cls, v: Any) -> tuple[ForkBoundary, ...]:
        return _coerce_model_tuple(v, ForkBoundary)

    @field_validator("merged_branches", mode="before")
    @classmethod
    def _coerce_cursors(cls, v: Any) -> tuple[MergeCursor, ...]:
        return _coerce_model_tuple(v, MergeCursor)

    def to_dict(self) -> dict[str, Any]:
        d = _SESSION_META_ADAPTER.dump_python(self, mode="json")
        for k in ("fork_item_index", "fork_anchor_ids", "cache_origin_session_id", "cache_origin_workdir", "cache_origin_shell", "fork_boundaries", "merged_branches", "worktree_path", "worktree_repo_root", "git_branch", "git_base_commit", "git_base_tree"):
            if d.get(k) in (None, "", []):
                d.pop(k, None)
        if self.fork_boundaries:
            d["fork_boundaries"] = [b.to_dict() for b in self.fork_boundaries]
        if self.merged_branches:
            d["merged_branches"] = [c.to_dict() for c in self.merged_branches]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionMeta:
        cleaned = {k: v for k, v in data.items() if v is not None or k == "fork_item_index"}
        cleaned.setdefault("session_id", "")
        cleaned.setdefault("workdir", "")
        return _SESSION_META_ADAPTER.validate_python(cleaned)


_TOOL_CALL_ADAPTER: TypeAdapter[ToolCall] = TypeAdapter(ToolCall)
_MERGE_CURSOR_ADAPTER: TypeAdapter[MergeCursor] = TypeAdapter(MergeCursor)
_FORK_BOUNDARY_ADAPTER: TypeAdapter[ForkBoundary] = TypeAdapter(ForkBoundary)
_SESSION_META_ADAPTER: TypeAdapter[SessionMeta] = TypeAdapter(SessionMeta)
