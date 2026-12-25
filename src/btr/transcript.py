"""Canonical model-editable transcript manager with Pydantic v2 schema validation and safe rollback."""
from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, assert_never

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr, ValidationError, field_validator

from .config import write_bytes_atomic, write_json_atomic
from .types import (
    AssistantItem,
    Attachment,
    CustomItem,
    HarnessNote,
    ToolCall,
    ToolResultItem,
    TranscriptItem,
    UserItem,
)


class TranscriptValidationError(ValueError):
    """Raised when `transcript.json` fails JSON decoding or strict schema validation."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prefix_digest_of(items: Sequence[TranscriptItem], count: int) -> str:
    if count <= 0:
        return sha256_bytes(b"[]")
    return sha256_bytes(json.dumps([it.to_dict() for it in items[:count]], separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def validate_tool_call_protocol(items: Sequence[TranscriptItem]) -> None:
    pending: collections.Counter[str] = collections.Counter()
    pending_idx: int | None = None
    for idx, it in enumerate(items):
        if isinstance(it, ToolResultItem):
            if not (cid := it.call_id.strip()):
                raise ValueError(f"item[{idx}] has tool result with empty call_id")
            if pending[cid] <= 0:
                raise ValueError(f"item[{idx}] has unmatched or duplicate tool result for call_id {cid!r}")
            pending[cid] -= 1
            if pending[cid] == 0:
                del pending[cid]
            if not pending:
                pending_idx = None
            continue
        if pending:
            raise ValueError(f"item[{idx}] ({it.role}) interleaved before unanswered tool_call(s) {sorted(pending)} from item[{pending_idx}]")
        if isinstance(it, AssistantItem) and it.tool_calls:
            for tc_idx, tc in enumerate(it.tool_calls):
                if not (cid := tc.id.strip()):
                    raise ValueError(f"item[{idx}].tool_calls[{tc_idx}] has empty tool_call id")
                pending[cid] += 1
            pending_idx = idx
    if pending:
        raise ValueError(f"unanswered tool_call(s) {sorted(pending)} at end of slice (from item[{pending_idx}])")


def _reject_json_constant(token: str) -> Any:
    raise TranscriptValidationError(f"invalid JSON constant {token!r} in transcript.json")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _RawToolCall(_StrictModel):
    id: StrictStr = ""
    name: StrictStr = "shell"
    command: StrictStr
    description: StrictStr = ""
    timeout_s: StrictInt | None = None
    thought_signature: StrictStr | None = ""


class _RawUser(_StrictModel):
    id: StrictStr = ""
    content: StrictStr


class _RawAssistant(_StrictModel):
    id: StrictStr = ""
    content: StrictStr = ""
    tool_calls: list[_RawToolCall] | None = None


class _RawTool(_StrictModel):
    id: StrictStr = ""
    call_id: StrictStr
    command: StrictStr = ""
    exit_code: StrictInt = 0
    output: StrictStr = ""
    output_path: StrictStr = ""
    attachments: list[Attachment] | None = None

    @field_validator("attachments", mode="before")
    @classmethod
    def _val_atts(cls, v: Any) -> Any:
        if v is None:
            return None
        if not isinstance(v, list):
            raise ValueError("attachments must be a list")
        return [a if isinstance(a, Attachment) else Attachment.from_dict(a) if isinstance(a, Mapping) else (_ for _ in ()).throw(ValueError("attachment must be a JSON object")) for a in v]


class _RawHarness(_StrictModel):
    id: StrictStr = ""
    content: StrictStr


def _format_val_err(index: int, exc: ValidationError) -> str:
    err = exc.errors()[0]
    path = f"item[{index}]" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err.get("loc", ()))
    return f"{path}: {err.get('msg', str(exc))}"


def parse_transcript_item(raw_item: Any, index: int) -> TranscriptItem:
    if not isinstance(raw_item, dict):
        raise TranscriptValidationError(f"item[{index}] must be a JSON object, got {type(raw_item).__name__}")
    raw_role = raw_item.get("role")
    if not isinstance(raw_role, str) or not raw_role.strip():
        raise TranscriptValidationError(f"item[{index}].role must be a non-empty string, got {type(raw_role).__name__ if raw_role is not None else 'missing'}")
    try:
        match raw_role.strip():
            case "user":
                u = _RawUser.model_validate(raw_item)
                return UserItem(id=u.id or f"u_{uuid.uuid4().hex[:8]}", content=u.content)
            case "assistant":
                a = _RawAssistant.model_validate(raw_item)
                calls = tuple(ToolCall(id=tc.id, name=tc.name or "shell", command=tc.command, description=tc.description, timeout_s=tc.timeout_s, thought_signature=tc.thought_signature or "") for tc in (a.tool_calls or ()))
                return AssistantItem(id=a.id or f"a_{uuid.uuid4().hex[:8]}", content=a.content, tool_calls=calls)
            case "tool":
                t = _RawTool.model_validate(raw_item)
                return ToolResultItem(id=t.id or f"t_{uuid.uuid4().hex[:8]}", call_id=t.call_id, command=t.command, exit_code=t.exit_code, output=t.output, output_path=t.output_path, attachments=tuple(t.attachments or ()))
            case "harness":
                h = _RawHarness.model_validate(raw_item)
                return HarnessNote(id=h.id or f"h_{uuid.uuid4().hex[:8]}", content=h.content)
            case custom_role:
                return CustomItem(role=custom_role, data=dict(raw_item))
    except ValidationError as exc:
        raise TranscriptValidationError(_format_val_err(index, exc)) from exc


def parse_transcript(raw: bytes | str) -> list[TranscriptItem]:
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TranscriptValidationError(f"transcript.json is not valid UTF-8: {exc}") from exc
    else:
        text = raw
    try:
        data = json.loads(text, parse_constant=_reject_json_constant)
    except TranscriptValidationError:
        raise
    except ValueError as exc:
        raise TranscriptValidationError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict) or "items" not in data:
        raise TranscriptValidationError('transcript.json must be a JSON object with an "items" list')
    if not isinstance(raw_items := data["items"], list):
        raise TranscriptValidationError(f'transcript.json "items" must be a list, got {type(raw_items).__name__}')
    return [parse_transcript_item(item, i) for i, item in enumerate(raw_items)]


@dataclass(slots=True, frozen=True)
class EditEvent:
    ok: bool
    when: str
    items_before: int
    items_after: int
    tail_kept: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    error: str = ""
    rejected_path: str = ""


class TranscriptManager:
    def __init__(self, session_dir: Path) -> None:
        self.session_dir = Path(session_dir)
        self.state_dir = self.session_dir / ".state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.session_dir / "transcript.json"
        self.last_good_path = self.state_dir / "transcript.last_good.json"
        self.rejected_path = self.state_dir / "transcript.rejected.json"
        self.items: list[TranscriptItem] = []
        self.saved_sha = ""
        self.saved_len = self.saved_bytes = self.version = 0
        self.edited_pending = False
        self._pending_user: UserItem | None = None

    def to_payload(self) -> dict[str, Any]:
        return {"items": [it.to_dict() for it in self.items]}

    def _stash_rejected(self, raw: bytes) -> str:
        write_bytes_atomic(self.rejected_path, raw)
        return str(self.rejected_path)

    def _clear_non_regular_transcript_path(self) -> str:
        if not self.path.exists() or self.path.is_file():
            return ""
        stash_dir = self.state_dir / f"transcript.rejected.dir.{uuid.uuid4().hex[:8]}"
        try:
            os.replace(self.path, stash_dir)
            return str(stash_dir)
        except OSError:
            if self.path.is_dir():
                with contextlib.suppress(OSError):
                    shutil.move(str(self.path), str(stash_dir))
                    return str(stash_dir)
                with contextlib.suppress(OSError):
                    shutil.rmtree(self.path)
            return ""

    def _write_disk(self, *, update_len: bool) -> bytes:
        if self.path.exists() and not self.path.is_file():
            self._clear_non_regular_transcript_path()
        raw = write_json_atomic(self.path, self.to_payload())
        self.saved_sha, self.saved_bytes = sha256_bytes(raw), len(raw)
        if update_len:
            self.saved_len = len(self.items)
        return raw

    def load_existing(self) -> bool:
        if not self.path.exists():
            return False
        if not self.path.is_file():
            self._clear_non_regular_transcript_path()
            if self.last_good_path.is_file():
                self.items = parse_transcript(self.last_good_path.read_bytes())
                self.edited_pending = False
                self.save(mark_good=True)
                return True
            raise TranscriptValidationError(f"transcript.json is not a regular file: {self.path}")
        raw = self.path.read_bytes()
        try:
            self.items = parse_transcript(raw)
            self.saved_sha, self.saved_bytes, self.saved_len = sha256_bytes(raw), len(raw), len(self.items)
            return True
        except TranscriptValidationError:
            if self.last_good_path.is_file():
                self._stash_rejected(raw)
                self.items = parse_transcript(self.last_good_path.read_bytes())
                self.edited_pending = False
                self.save(mark_good=True)
                return True
            raise

    def save(self, *, mark_good: bool = True) -> None:
        raw = self._write_disk(update_len=True)
        if mark_good and not self.edited_pending:
            write_bytes_atomic(self.last_good_path, raw)

    def mark_accepted(self) -> None:
        self.edited_pending, self._pending_user = False, None
        if self.path.is_file():
            try:
                raw = self.path.read_bytes()
            except OSError:
                raw = (json.dumps(self.to_payload(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            write_bytes_atomic(self.last_good_path, raw)

    def rollback_to_last_good(self) -> bool:
        if not self.last_good_path.is_file():
            return False
        restored = parse_transcript(self.last_good_path.read_bytes())
        if (p := self._pending_user) is not None and not any(isinstance(it, UserItem) and it.id == p.id for it in restored):
            restored.append(p)
        self.items, self.edited_pending = restored, False
        self.version += 1
        self.save(mark_good=True)
        return True

    def prefix_digest(self, count: int) -> str:
        return prefix_digest_of(self.items, count)

    def flush_inflight(self) -> None:
        self._write_disk(update_len=False)

    def append_items(self, items: Sequence[TranscriptItem]) -> None:
        if items:
            self.items.extend(items)
            self.edited_pending, self._pending_user = False, None
            self.save(mark_good=True)

    def replace_items(self, items: Sequence[TranscriptItem]) -> None:
        self.items, self.edited_pending, self._pending_user = list(items), False, None
        self.version += 1
        self.save(mark_good=True)

    def detect_and_load_edit(self, when: str = "before_call") -> EditEvent | None:
        if not self.path.exists():
            return None
        b_len, b_bytes = self.saved_len, self.saved_bytes
        if not self.path.is_file():
            stashed = self._clear_non_regular_transcript_path()
            self._write_disk(update_len=True)
            return EditEvent(ok=False, when=when, items_before=b_len, items_after=b_len, bytes_before=b_bytes, error="transcript.json was replaced with a non-regular file (e.g. directory)", rejected_path=stashed)
        try:
            raw = self.path.read_bytes()
        except OSError as exc:
            return EditEvent(ok=False, when=when, items_before=b_len, items_after=b_len, bytes_before=b_bytes, error=f"could not read transcript.json: {exc}")
        if (digest := sha256_bytes(raw)) == self.saved_sha:
            return None
        tail = self.items[b_len:]
        try:
            parsed = parse_transcript(raw)
        except TranscriptValidationError as exc:
            rejected = self._stash_rejected(raw)
            self._write_disk(update_len=True)
            return EditEvent(ok=False, when=when, items_before=b_len, items_after=b_len, bytes_before=b_bytes, bytes_after=len(raw), error=str(exc), rejected_path=rejected)
        if not self.edited_pending and self.items:
            write_bytes_atomic(self.last_good_path, (json.dumps(self.to_payload(), indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        parsed_ids = {gid for it in parsed if isinstance((gid := getattr(it, "id", "")), str) and gid}
        kept_tail: list[TranscriptItem] = []
        skipping = True
        for t_item in tail:
            if skipping and isinstance((tid := getattr(t_item, "id", "")), str) and tid and tid in parsed_ids:
                continue
            skipping = False
            kept_tail.append(t_item)
        self.items, self.saved_sha, self.saved_bytes, self.saved_len, self.edited_pending = parsed + kept_tail, digest, len(raw), len(parsed), True
        return EditEvent(ok=True, when=when, items_before=b_len, items_after=len(parsed), tail_kept=len(kept_tail), bytes_before=b_bytes, bytes_after=len(raw))

    def append_user(self, content: str, *, track_pending: bool = True) -> UserItem:
        item = UserItem(id=f"u_{uuid.uuid4().hex[:8]}", content=content)
        self.items.append(item)
        if track_pending:
            self._pending_user = item
        return item

    def append_assistant(self, content: str, tool_calls: Sequence[ToolCall | Mapping[str, Any]] | None = None) -> AssistantItem:
        item = AssistantItem(id=f"a_{uuid.uuid4().hex[:8]}", content=content, tool_calls=tuple(tc if isinstance(tc, ToolCall) else ToolCall.from_dict(tc) for tc in (tool_calls or ())))
        self.items.append(item)
        return item

    def append_tool_result(self, call_id: str, *, command: str, exit_code: int, output: str, output_path: str = "", attachments: Sequence[Attachment] = ()) -> ToolResultItem:
        item = ToolResultItem(id=f"t_{uuid.uuid4().hex[:8]}", call_id=call_id, command=command, exit_code=exit_code, output=output, output_path=output_path, attachments=tuple(attachments))
        self.items.append(item)
        return item

    def append_harness_note(self, content: str) -> HarnessNote:
        item = HarnessNote(id=f"h_{uuid.uuid4().hex[:8]}", content=content)
        self.items.append(item)
        return item

    def open_tool_calls(self) -> list[ToolCall]:
        answered = collections.Counter(it.call_id for it in self.items if isinstance(it, ToolResultItem))
        dangling: list[ToolCall] = []
        for it in self.items:
            if isinstance(it, AssistantItem):
                for tc in it.tool_calls:
                    if answered[tc.id] > 0:
                        answered[tc.id] -= 1
                    else:
                        dangling.append(tc)
        return dangling

    def repair_open_calls(self, placeholder: str) -> int:
        dangling = self.open_tool_calls()
        for tc in dangling:
            self.append_tool_result(tc.id, command=tc.command, exit_code=-1, output=placeholder)
        return len(dangling)

    def user_turn_indices(self) -> list[tuple[int, str]]:
        return [(i, it.content.strip().splitlines()[0] if it.content.strip() else "(empty)") for i, it in enumerate(self.items) if isinstance(it, UserItem)]

    def rewind_to(self, item_index: int) -> dict[str, Any]:
        if not (0 <= item_index < len(self.items)):
            raise IndexError(f"rewind item_index {item_index} out of range (0..{len(self.items) - 1})")
        target = self.items[item_index]
        rewound = target.content if isinstance(target, (UserItem, AssistantItem, HarnessNote)) else ""
        before = len(self.items)
        self.replace_items(self.items[:item_index])
        return {"removed_items": before - len(self.items), "remaining_items": len(self.items), "rewound_prompt": rewound}

    def recent_exchanges(self, limit: int = 2) -> list[tuple[str, str]]:
        return [(str(it.role), it.content.strip().splitlines()[0]) for it in self.items if isinstance(it, (UserItem, AssistantItem)) and it.content.strip()][-(limit * 2) :]


def _serialize_item(item: TranscriptItem) -> str:
    match item:
        case UserItem(content=content):
            return f"[USER]\n{content}"
        case AssistantItem(content=content, tool_calls=calls):
            return "[ASSISTANT]\n" + "\n".join([*([content.strip()] if content.strip() else []), *(f"[TOOL_CALL id={tc.id}] ({tc.description}) $ {tc.command}" for tc in calls)])
        case ToolResultItem(call_id=cid, exit_code=rc, command=cmd, output=out):
            return f"[TOOL_RESULT call_id={cid} exit={rc}]{f' $ {cmd}' if cmd else ''}\n{out}"
        case HarnessNote(content=content):
            return content
        case CustomItem(role=role, data=data):
            body = data["content"] if isinstance(data.get("content"), str) else json.dumps(dict(data), ensure_ascii=False)
            return f"[{role.upper()}]\n{body}"
        case _ as unreachable:
            assert_never(unreachable)


def serialize_items(items: Sequence[TranscriptItem | Mapping[str, Any]]) -> str:
    item_types = (UserItem, AssistantItem, ToolResultItem, HarnessNote, CustomItem)
    return "\n\n".join(b for i, raw in enumerate(items) if (b := _serialize_item(raw if isinstance(raw, item_types) else parse_transcript_item(raw, i))).strip())
