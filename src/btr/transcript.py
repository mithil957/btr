"""Canonical model-editable transcript manager with strict schema validation and safe rollback."""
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


def _reject_json_constant(token: str) -> Any:
    raise TranscriptValidationError(f"invalid JSON constant {token!r} in transcript.json")


def _expect_str(obj: Mapping[str, Any], field: str, idx: int, *, required: bool = True, default: str = "") -> str:
    if field not in obj:
        if required:
            raise TranscriptValidationError(f"item[{idx}].{field} is required and must be a string")
        return default
    val = obj[field]
    if not isinstance(val, str):
        raise TranscriptValidationError(f"item[{idx}].{field} must be a string, got {type(val).__name__}")
    return val


def _expect_int(obj: Mapping[str, Any], field: str, idx: int, *, required: bool = False, default: int = 0) -> int:
    if field not in obj:
        if required:
            raise TranscriptValidationError(f"item[{idx}].{field} is required and must be an integer")
        return default
    val = obj[field]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TranscriptValidationError(f"item[{idx}].{field} must be an integer, got {type(val).__name__}")
    return val


def _parse_tool_call(raw_tc: Any, item_idx: int, tc_idx: int) -> ToolCall:
    if not isinstance(raw_tc, dict):
        raise TranscriptValidationError(
            f"item[{item_idx}].tool_calls[{tc_idx}] must be an object, got {type(raw_tc).__name__}"
        )
    prefix = f"item[{item_idx}].tool_calls[{tc_idx}]"
    tc_id = raw_tc.get("id", "")
    if not isinstance(tc_id, str):
        raise TranscriptValidationError(f"{prefix}.id must be a string, got {type(tc_id).__name__}")
    tc_name = raw_tc.get("name", "shell")
    if not isinstance(tc_name, str):
        raise TranscriptValidationError(f"{prefix}.name must be a string, got {type(tc_name).__name__}")
    if "command" not in raw_tc or not isinstance(raw_tc["command"], str):
        got = type(raw_tc["command"]).__name__ if "command" in raw_tc else "missing"
        raise TranscriptValidationError(f"{prefix}.command must be a string, got {got}")
    tc_desc = raw_tc.get("description", "")
    if not isinstance(tc_desc, str):
        raise TranscriptValidationError(f"{prefix}.description must be a string, got {type(tc_desc).__name__}")

    raw_timeout = raw_tc.get("timeout_s")
    timeout_s: int | None
    if raw_timeout is None:
        timeout_s = None
    elif isinstance(raw_timeout, bool) or not isinstance(raw_timeout, int):
        raise TranscriptValidationError(f"{prefix}.timeout_s must be an integer, got {type(raw_timeout).__name__}")
    else:
        timeout_s = raw_timeout

    raw_sig = raw_tc.get("thought_signature")
    if raw_sig is None:
        thought_sig = ""
    elif not isinstance(raw_sig, str):
        raise TranscriptValidationError(
            f"{prefix}.thought_signature must be a string, got {type(raw_sig).__name__}"
        )
    else:
        thought_sig = raw_sig

    return ToolCall(
        id=tc_id,
        name=tc_name or "shell",
        command=raw_tc["command"],
        description=tc_desc,
        timeout_s=timeout_s,
        thought_signature=thought_sig,
    )


def parse_transcript_item(raw_item: Any, index: int) -> TranscriptItem:
    """Validate and parse one raw JSON object into a typed `TranscriptItem`."""
    if not isinstance(raw_item, dict):
        raise TranscriptValidationError(f"item[{index}] must be a JSON object, got {type(raw_item).__name__}")

    raw_role = raw_item.get("role")
    if not isinstance(raw_role, str) or not raw_role.strip():
        got = type(raw_role).__name__ if raw_role is not None else "missing"
        raise TranscriptValidationError(f"item[{index}].role must be a non-empty string, got {got}")
    role = raw_role.strip()

    match role:
        case "user":
            item_id = _expect_str(raw_item, "id", index, required=False, default="") or f"u_{uuid.uuid4().hex[:8]}"
            content = _expect_str(raw_item, "content", index, required=True)
            return UserItem(id=item_id, content=content)

        case "assistant":
            item_id = _expect_str(raw_item, "id", index, required=False, default="") or f"a_{uuid.uuid4().hex[:8]}"
            content = _expect_str(raw_item, "content", index, required=False, default="")
            raw_calls = raw_item.get("tool_calls")
            parsed_calls: list[ToolCall] = []
            if raw_calls is not None:
                if not isinstance(raw_calls, list):
                    raise TranscriptValidationError(
                        f"item[{index}].tool_calls must be a list of objects, got {type(raw_calls).__name__}"
                    )
                for j, raw_tc in enumerate(raw_calls):
                    parsed_calls.append(_parse_tool_call(raw_tc, index, j))
            return AssistantItem(id=item_id, content=content, tool_calls=tuple(parsed_calls))

        case "tool":
            item_id = _expect_str(raw_item, "id", index, required=False, default="") or f"t_{uuid.uuid4().hex[:8]}"
            call_id = _expect_str(raw_item, "call_id", index, required=True)
            command = _expect_str(raw_item, "command", index, required=False, default="")
            exit_code = _expect_int(raw_item, "exit_code", index, required=False, default=0)
            output = _expect_str(raw_item, "output", index, required=False, default="")
            output_path = _expect_str(raw_item, "output_path", index, required=False, default="")
            raw_atts = raw_item.get("attachments")
            parsed_atts: list[Attachment] = []
            if raw_atts is not None:
                if not isinstance(raw_atts, list):
                    raise TranscriptValidationError(
                        f"item[{index}].attachments must be a list of objects, got {type(raw_atts).__name__}"
                    )
                for j, raw_att in enumerate(raw_atts):
                    if not isinstance(raw_att, dict):
                        raise TranscriptValidationError(
                            f"item[{index}].attachments[{j}] must be an object, got {type(raw_att).__name__}"
                        )
                    try:
                        parsed_atts.append(Attachment.from_dict(raw_att))
                    except ValueError as exc:
                        raise TranscriptValidationError(f"item[{index}].attachments[{j}]: {exc}") from exc
            return ToolResultItem(
                id=item_id,
                call_id=call_id,
                command=command,
                exit_code=exit_code,
                output=output,
                output_path=output_path,
                attachments=tuple(parsed_atts),
            )

        case "harness":
            item_id = _expect_str(raw_item, "id", index, required=False, default="") or f"h_{uuid.uuid4().hex[:8]}"
            content = _expect_str(raw_item, "content", index, required=True)
            return HarnessNote(id=item_id, content=content)

        case custom_role:
            return CustomItem(role=custom_role, data=dict(raw_item))


def parse_transcript(raw: bytes | str) -> list[TranscriptItem]:
    """Strictly parse and validate `transcript.json` bytes/text into typed `TranscriptItem`s."""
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
    raw_items = data["items"]
    if not isinstance(raw_items, list):
        raise TranscriptValidationError(
            f'transcript.json "items" must be a list, got {type(raw_items).__name__}'
        )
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
    """Owns `<session_dir>/transcript.json`, `.state/transcript.last_good.json`, and rejected-edit stash."""

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = Path(session_dir)
        self.state_dir = self.session_dir / ".state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.session_dir / "transcript.json"
        self.last_good_path = self.state_dir / "transcript.last_good.json"
        self.rejected_path = self.state_dir / "transcript.rejected.json"

        self.items: list[TranscriptItem] = []
        self.saved_sha: str = ""
        self.saved_len: int = 0
        self.saved_bytes: int = 0
        self.version: int = 0
        self.edited_pending: bool = False
        self._pending_user: UserItem | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize active items to the canonical JSON envelope `{"items": [...]}`."""
        return {"items": [it.to_dict() for it in self.items]}

    def _stash_rejected(self, raw: bytes) -> str:
        write_bytes_atomic(self.rejected_path, raw)
        return str(self.rejected_path)

    def _clear_non_regular_transcript_path(self) -> str:
        """Move a rogue directory (or non-file node) occupying `transcript.json` into `.state/` safely."""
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

    def load_existing(self) -> bool:
        """Load and strictly validate `transcript.json`, falling back to `last_good` on any schema/JSON/FS error."""
        if not self.path.exists():
            return False
        if not self.path.is_file():
            self._clear_non_regular_transcript_path()
            if self.last_good_path.is_file():
                good_raw = self.last_good_path.read_bytes()
                self.items = parse_transcript(good_raw)
                self.edited_pending = False
                self.save(mark_good=True)
                return True
            raise TranscriptValidationError(f"transcript.json is not a regular file: {self.path}")
        raw = self.path.read_bytes()
        try:
            self.items = parse_transcript(raw)
            self.saved_sha = sha256_bytes(raw)
            self.saved_bytes = len(raw)
            self.saved_len = len(self.items)
            return True
        except TranscriptValidationError:
            if self.last_good_path.is_file():
                self._stash_rejected(raw)
                good_raw = self.last_good_path.read_bytes()
                self.items = parse_transcript(good_raw)
                self.edited_pending = False
                self.save(mark_good=True)
                return True
            raise

    def save(self, *, mark_good: bool = True) -> None:
        if self.path.exists() and not self.path.is_file():
            self._clear_non_regular_transcript_path()
        raw = write_json_atomic(self.path, self.to_payload())
        self.saved_sha = sha256_bytes(raw)
        self.saved_bytes = len(raw)
        self.saved_len = len(self.items)
        if mark_good and not self.edited_pending:
            write_bytes_atomic(self.last_good_path, raw)

    def mark_accepted(self) -> None:
        """Promote the current transcript to `transcript.last_good.json` after a successful model call."""
        self.edited_pending = False
        self._pending_user = None
        if self.path.is_file():
            try:
                raw = self.path.read_bytes()
            except OSError:
                raw = (json.dumps(self.to_payload(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            write_bytes_atomic(self.last_good_path, raw)

    def rollback_to_last_good(self) -> bool:
        """Restore `last_good` while preserving any unaccepted current-turn user prompt."""
        if not self.last_good_path.is_file():
            return False
        raw = self.last_good_path.read_bytes()
        restored = parse_transcript(raw)
        pending = self._pending_user
        if pending is not None and not any(isinstance(it, UserItem) and it.id == pending.id for it in restored):
            restored.append(pending)
        self.items = restored
        self.edited_pending = False
        self.version += 1
        self.save(mark_good=True)
        return True

    def prefix_digest(self, count: int) -> str:
        """Return a deterministic SHA-256 digest of the first *count* items for prefix-stability checks."""
        if count <= 0:
            return sha256_bytes(b"[]")
        payload = json.dumps(
            [it.to_dict() for it in self.items[:count]],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return sha256_bytes(payload)

    def append_items(self, items: Sequence[TranscriptItem]) -> None:
        """Append items strictly at the tail without mutating prior prefix or bumping `version`."""
        if not items:
            return
        self.items.extend(items)
        self.edited_pending = False
        self._pending_user = None
        self.save(mark_good=True)

    def replace_items(self, items: Sequence[TranscriptItem]) -> None:
        """Replace all transcript items, advance `version`, and persist both active and `last_good`."""
        self.items = list(items)
        self.edited_pending = False
        self._pending_user = None
        self.version += 1
        self.save(mark_good=True)

    def _restore_valid_disk_file(self) -> None:
        """Heal `transcript.json` on disk from valid in-memory items without touching `last_good`."""
        if self.path.exists() and not self.path.is_file():
            self._clear_non_regular_transcript_path()
        raw = write_json_atomic(self.path, self.to_payload())
        self.saved_sha = sha256_bytes(raw)
        self.saved_bytes = len(raw)
        self.saved_len = len(self.items)

    def detect_and_load_edit(self, when: str = "before_call") -> EditEvent | None:
        """Detect external/model edits to `transcript.json`; stash rejected drafts and preserve mid-turn tail."""
        if not self.path.exists():
            return None
        before_len = self.saved_len
        before_bytes = self.saved_bytes
        if not self.path.is_file():
            stashed = self._clear_non_regular_transcript_path()
            self._restore_valid_disk_file()
            return EditEvent(
                ok=False,
                when=when,
                items_before=before_len,
                items_after=before_len,
                bytes_before=before_bytes,
                bytes_after=0,
                error="transcript.json was replaced with a non-regular file (e.g. directory)",
                rejected_path=stashed,
            )
        try:
            raw = self.path.read_bytes()
        except OSError as exc:
            return EditEvent(
                ok=False,
                when=when,
                items_before=before_len,
                items_after=before_len,
                bytes_before=before_bytes,
                bytes_after=0,
                error=f"could not read transcript.json: {exc}",
            )
        digest = sha256_bytes(raw)
        if digest == self.saved_sha:
            return None

        tail = self.items[before_len:]
        try:
            parsed = parse_transcript(raw)
        except TranscriptValidationError as exc:
            rejected = self._stash_rejected(raw)
            self._restore_valid_disk_file()
            return EditEvent(
                ok=False,
                when=when,
                items_before=before_len,
                items_after=before_len,
                bytes_before=before_bytes,
                bytes_after=len(raw),
                error=str(exc),
                rejected_path=rejected,
            )

        # Preserve complete pre-edit in-memory state (including Turn 1 assistant/tool tail on mid-turn edits)
        # into `last_good` before activating the pending edit so rollback never wipes completed turns.
        if not self.edited_pending and self.items:
            pre_edit_raw = (json.dumps(self.to_payload(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            write_bytes_atomic(self.last_good_path, pre_edit_raw)

        self.items = parsed + tail
        self.saved_sha = digest
        self.saved_bytes = len(raw)
        self.saved_len = len(parsed)
        self.edited_pending = True
        return EditEvent(
            ok=True,
            when=when,
            items_before=before_len,
            items_after=len(parsed),
            tail_kept=len(tail),
            bytes_before=before_bytes,
            bytes_after=len(raw),
        )

    def append_user(self, content: str, *, track_pending: bool = True) -> UserItem:
        item = UserItem(id=f"u_{uuid.uuid4().hex[:8]}", content=content)
        self.items.append(item)
        if track_pending:
            self._pending_user = item
        return item

    def append_assistant(
        self,
        content: str,
        tool_calls: Sequence[ToolCall | Mapping[str, Any]] | None = None,
    ) -> AssistantItem:
        parsed_calls: list[ToolCall] = []
        if tool_calls:
            for tc in tool_calls:
                if isinstance(tc, ToolCall):
                    parsed_calls.append(tc)
                else:
                    parsed_calls.append(ToolCall.from_dict(tc))
        item = AssistantItem(
            id=f"a_{uuid.uuid4().hex[:8]}",
            content=content,
            tool_calls=tuple(parsed_calls),
        )
        self.items.append(item)
        return item

    def append_tool_result(
        self,
        call_id: str,
        *,
        command: str,
        exit_code: int,
        output: str,
        output_path: str = "",
        attachments: Sequence[Attachment] = (),
    ) -> ToolResultItem:
        item = ToolResultItem(
            id=f"t_{uuid.uuid4().hex[:8]}",
            call_id=call_id,
            command=command,
            exit_code=exit_code,
            output=output,
            output_path=output_path,
            attachments=tuple(attachments),
        )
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
            self.append_tool_result(
                tc.id,
                command=tc.command,
                exit_code=-1,
                output=placeholder,
            )
        return len(dangling)

    def user_turn_indices(self) -> list[tuple[int, str]]:
        """Return `(item_index, first_line_preview)` for every user message in the active transcript."""
        turns: list[tuple[int, str]] = []
        for idx, it in enumerate(self.items):
            if not isinstance(it, UserItem):
                continue
            text = it.content.strip()
            preview = text.splitlines()[0] if text else "(empty)"
            turns.append((idx, preview))
        return turns

    def rewind_to(self, item_index: int) -> dict[str, Any]:
        """Truncate active transcript to `items[:item_index]` and persist both transcript and last_good."""
        if item_index < 0 or item_index >= len(self.items):
            raise IndexError(f"rewind item_index {item_index} out of range (0..{len(self.items) - 1})")
        target = self.items[item_index]
        rewound_prompt = target.content if isinstance(target, (UserItem, AssistantItem, HarnessNote)) else ""
        before = len(self.items)
        self.items = self.items[:item_index]
        self.edited_pending = False
        self._pending_user = None
        self.version += 1
        self.save(mark_good=True)
        return {
            "removed_items": before - len(self.items),
            "remaining_items": len(self.items),
            "rewound_prompt": rewound_prompt,
        }

    def recent_exchanges(self, limit: int = 2) -> list[tuple[str, str]]:
        """Return up to the last `limit * 2` `(role, preview)` user/assistant text items."""
        out: list[tuple[str, str]] = []
        for it in self.items:
            if isinstance(it, (UserItem, AssistantItem)):
                text = it.content.strip()
                if text:
                    out.append((it.role, text.splitlines()[0]))
        return out[-(limit * 2) :]


def _serialize_item(item: TranscriptItem) -> str:
    match item:
        case UserItem(content=content):
            return f"[USER]\n{content}"
        case AssistantItem(content=content, tool_calls=tool_calls):
            parts: list[str] = []
            text = content.strip()
            if text:
                parts.append(text)
            for tc in tool_calls:
                parts.append(f"[TOOL_CALL id={tc.id}] ({tc.description}) $ {tc.command}")
            return "[ASSISTANT]\n" + "\n".join(parts)
        case ToolResultItem(call_id=cid, exit_code=rc, command=cmd, output=out):
            header = f"[TOOL_RESULT call_id={cid} exit={rc}]" + (f" $ {cmd}" if cmd else "")
            return f"{header}\n{out}"
        case HarnessNote(content=content):
            return content
        case CustomItem(role=role, data=data):
            if isinstance(data.get("content"), str):
                return f"[{role.upper()}]\n{data['content']}"
            return f"[{role.upper()}]\n{json.dumps(dict(data), ensure_ascii=False)}"
        case _ as unreachable:
            assert_never(unreachable)


def serialize_items(items: Sequence[TranscriptItem | Mapping[str, Any]]) -> str:
    """Render canonical transcript items cleanly for text/stream-json model providers."""
    blocks: list[str] = []
    for i, raw in enumerate(items):
        typed = raw if isinstance(raw, (UserItem, AssistantItem, ToolResultItem, HarnessNote, CustomItem)) else parse_transcript_item(raw, i)
        block = _serialize_item(typed)
        if block.strip():
            blocks.append(block)
    return "\n\n".join(blocks)
