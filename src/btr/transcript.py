"""Canonical model-editable transcript manager with mid-turn tail preservation and rollback."""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import write_json_atomic


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class EditEvent:
    ok: bool
    when: str
    items_before: int
    items_after: int
    tail_kept: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    error: str = ""


class TranscriptManager:
    """Owns `<session_dir>/transcript.json` and `.state/transcript.last_good.json`."""

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = Path(session_dir)
        self.state_dir = self.session_dir / ".state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.session_dir / "transcript.json"
        self.last_good_path = self.state_dir / "transcript.last_good.json"

        self.items: list[dict[str, Any]] = []
        self.saved_sha: str = ""
        self.saved_len: int = 0
        self.saved_bytes: int = 0
        self.edited_pending: bool = False

    def load_existing(self) -> bool:
        """Load transcript.json (or fall back to transcript.last_good.json) on session resume."""
        if not self.path.exists():
            return False
        raw = self.path.read_bytes()
        try:
            data = json.loads(raw.decode("utf-8"))
            items = data["items"] if isinstance(data, dict) else data
            if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
                raise ValueError("transcript.json must contain {\"items\": [{...}, ...]}")
            self.items = items
            self.saved_sha = sha256_bytes(raw)
            self.saved_bytes = len(raw)
            self.saved_len = len(self.items)
            return True
        except Exception:
            if self.last_good_path.is_file():
                good_raw = self.last_good_path.read_bytes()
                good_data = json.loads(good_raw.decode("utf-8"))
                self.items = good_data["items"] if isinstance(good_data, dict) else good_data
                self.saved_sha = ""
                self.saved_bytes = len(good_raw)
                self.saved_len = len(self.items)
                return True
            raise

    def save(self, *, mark_good: bool = True) -> None:
        raw = write_json_atomic(self.path, {"items": self.items})
        self.saved_sha = sha256_bytes(raw)
        self.saved_bytes = len(raw)
        self.saved_len = len(self.items)
        if mark_good and not self.edited_pending:
            shutil.copyfile(self.path, self.last_good_path)

    def mark_accepted(self) -> None:
        """Promote the current transcript to transcript.last_good.json after a successful model call."""
        self.edited_pending = False
        if self.path.is_file():
            shutil.copyfile(self.path, self.last_good_path)

    def rollback_to_last_good(self) -> bool:
        if not self.last_good_path.is_file():
            return False
        raw = self.last_good_path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        self.items = data["items"] if isinstance(data, dict) else data
        self.edited_pending = False
        self.save(mark_good=True)
        return True

    def detect_and_load_edit(self, when: str = "before_call") -> EditEvent | None:
        """Detect external/model edits to transcript.json; preserve mid-turn in-memory tail."""
        if not self.path.exists():
            return None
        raw = self.path.read_bytes()
        digest = sha256_bytes(raw)
        if digest == self.saved_sha:
            return None

        before_len = self.saved_len
        before_bytes = self.saved_bytes
        tail = self.items[before_len:]
        try:
            data = json.loads(raw.decode("utf-8"))
            parsed = data["items"] if isinstance(data, dict) else data
            if not isinstance(parsed, list) or not all(isinstance(i, dict) for i in parsed):
                raise ValueError('expected {"items": [{...}, ...]}')
        except Exception as exc:
            # Record digest so we don't repeatedly re-report the exact same broken file.
            self.saved_sha = digest
            return EditEvent(
                ok=False,
                when=when,
                items_before=before_len,
                items_after=before_len,
                bytes_before=before_bytes,
                bytes_after=len(raw),
                error=str(exc),
            )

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

    def append_user(self, content: str) -> dict[str, Any]:
        item = {"id": f"u_{uuid.uuid4().hex[:8]}", "role": "user", "content": content}
        self.items.append(item)
        return item

    def append_assistant(self, content: str, tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        item: dict[str, Any] = {"id": f"a_{uuid.uuid4().hex[:8]}", "role": "assistant", "content": content}
        if tool_calls:
            item["tool_calls"] = tool_calls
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
    ) -> dict[str, Any]:
        item: dict[str, Any] = {
            "id": f"t_{uuid.uuid4().hex[:8]}",
            "role": "tool",
            "call_id": call_id,
            "command": command,
            "exit_code": exit_code,
            "output": output,
        }
        if output_path:
            item["output_path"] = output_path
        self.items.append(item)
        return item

    def append_harness_note(self, content: str) -> dict[str, Any]:
        item = {"id": f"h_{uuid.uuid4().hex[:8]}", "role": "harness", "content": content}
        self.items.append(item)
        return item

    def open_tool_calls(self) -> list[dict[str, Any]]:
        answered = {
            str(it.get("call_id"))
            for it in self.items
            if it.get("role") == "tool" and it.get("call_id") is not None
        }
        dangling: list[dict[str, Any]] = []
        for it in self.items:
            if it.get("role") != "assistant":
                continue
            for tc in it.get("tool_calls") or []:
                if isinstance(tc, dict) and str(tc.get("id") or "") not in answered:
                    dangling.append(tc)
        return dangling

    def repair_open_calls(self, placeholder: str) -> int:
        dangling = self.open_tool_calls()
        for tc in dangling:
            self.append_tool_result(
                str(tc.get("id") or ""),
                command=str(tc.get("command") or ""),
                exit_code=-1,
                output=placeholder,
            )
        return len(dangling)

    def user_turn_indices(self) -> list[tuple[int, str]]:
        """Return `(item_index, first_line_preview)` for every user message in the active transcript."""
        turns: list[tuple[int, str]] = []
        for idx, it in enumerate(self.items):
            if it.get("role") != "user":
                continue
            text = str(it.get("content") or "").strip()
            preview = text.splitlines()[0] if text else "(empty)"
            turns.append((idx, preview))
        return turns

    def rewind_to(self, item_index: int) -> dict[str, Any]:
        """Truncate active transcript to `items[:item_index]` and persist both transcript and last_good."""
        if item_index < 0 or item_index >= len(self.items):
            raise IndexError(f"rewind item_index {item_index} out of range (0..{len(self.items) - 1})")
        target = self.items[item_index]
        rewound_prompt = str(target.get("content") or "")
        before = len(self.items)
        self.items = self.items[:item_index]
        self.edited_pending = False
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
            role = str(it.get("role") or "")
            if role not in ("user", "assistant"):
                continue
            text = str(it.get("content") or "").strip()
            if not text:
                continue
            out.append((role, text.splitlines()[0]))
        return out[-(limit * 2):]


def serialize_items(items: list[dict[str, Any]]) -> str:
    """Render canonical transcript items cleanly for text/stream-json model providers."""
    blocks: list[str] = []
    for it in items:
        role = str(it.get("role") or "note").lower()
        if role == "user":
            blocks.append(f"[USER]\n{it.get('content', '')}")
        elif role == "assistant":
            parts: list[str] = []
            text = str(it.get("content") or "").strip()
            if text:
                parts.append(text)
            for tc in it.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                cid = tc.get("id", "")
                desc = tc.get("description", "")
                cmd = tc.get("command", "")
                parts.append(f"[TOOL_CALL id={cid}] ({desc}) $ {cmd}")
            blocks.append("[ASSISTANT]\n" + "\n".join(parts))
        elif role == "tool":
            cid = it.get("call_id", "")
            rc = it.get("exit_code", "")
            cmd = it.get("command", "")
            out = str(it.get("output") or "")
            header = f"[TOOL_RESULT call_id={cid} exit={rc}]" + (f" $ {cmd}" if cmd else "")
            blocks.append(f"{header}\n{out}")
        elif role == "harness":
            blocks.append(str(it.get("content") or ""))
        else:
            # Preserve any custom summary/note object the model wrote while editing transcript.json.
            if "content" in it and isinstance(it["content"], str):
                blocks.append(f"[{role.upper()}]\n{it['content']}")
            else:
                blocks.append(f"[{role.upper()}]\n{json.dumps(it, ensure_ascii=False)}")
    return "\n\n".join(b for b in blocks if b.strip())
