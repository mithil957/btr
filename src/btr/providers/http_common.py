"""Shared async HTTP helpers (lazy `httpx` import, status classification, SSE JSON framing, attachment encoding)."""
from __future__ import annotations

import base64
import contextlib
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from ..auth import redact_secret
from ..types import ALLOWED_ATTACHMENT_MIME_TYPES, Attachment
from ..view import MAX_ATTACHMENT_BYTES
from .base import ProviderError, ProviderRequestError, ProviderTransientError

__all__ = [
    "classify_http_status",
    "extract_http_error_detail",
    "import_httpx",
    "iter_sse_json",
    "read_attachment_base64",
]

_TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504, 529})
_REQUEST_HTTP_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 413, 422})


def import_httpx(provider_label: str = "Direct HTTP") -> Any:
    """Lazily import `httpx` so CLI subcommands (`mem`, `ctx`, `view`, `acp`) avoid HTTP import overhead."""
    try:
        import httpx
    except ImportError as exc:
        raise ProviderError(
            f"{provider_label} provider requires dependency `httpx`. "
            "Install it with: uv pip install 'btr[http]' (or pip install httpx)."
        ) from exc
    return httpx


def classify_http_status(
    status_code: int,
    detail: str,
    *,
    provider_label: str = "HTTP",
    secret: str | None = None,
) -> ProviderError:
    """Map an HTTP response status code directly to `ProviderTransientError` or `ProviderRequestError`."""
    safe_detail = redact_secret(detail.strip(), secret)
    msg = f"{provider_label} HTTP {status_code}: {safe_detail}" if safe_detail else f"{provider_label} HTTP {status_code}"
    if status_code in _TRANSIENT_HTTP_CODES or status_code >= 500:
        return ProviderTransientError(msg)
    if status_code in _REQUEST_HTTP_CODES or 400 <= status_code < 500:
        return ProviderRequestError(msg)
    return ProviderError(msg)


def extract_http_error_detail(raw_body: str, *, secret: str | None = None) -> str:
    """Extract a readable error message from OpenAI/Gemini JSON error envelopes without leaking secrets."""
    txt = redact_secret(raw_body.strip(), secret)
    if not txt:
        return ""
    try:
        parsed = json.loads(txt)
    except ValueError:
        return txt[:500]
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or "").strip()
            status = str(err.get("status") or err.get("code") or err.get("type") or "").strip()
            if status and msg:
                return redact_secret(f"{status}: {msg}", secret)
            if msg:
                return redact_secret(msg, secret)
        elif isinstance(err, str) and err.strip():
            return redact_secret(err.strip(), secret)
    return txt[:500]


async def iter_sse_json(response: Any) -> AsyncIterator[dict[str, Any]]:
    """Yield decoded JSON dicts from an async SSE `httpx.Response`, handling multi-line `data:` frames."""
    data_buf: list[str] = []
    async for raw_line in response.aiter_lines():
        line = raw_line.rstrip("\r")
        if not line:
            if not data_buf:
                continue
            payload_str = "\n".join(data_buf).strip()
            data_buf.clear()
            if not payload_str or payload_str == "[DONE]":
                continue
            try:
                chunk = json.loads(payload_str)
            except ValueError:
                continue
            if isinstance(chunk, dict):
                yield chunk
            continue
        if line.startswith("data:"):
            data_buf.append(line[5:].lstrip())

    if data_buf:
        payload_str = "\n".join(data_buf).strip()
        if payload_str and payload_str != "[DONE]":
            with contextlib.suppress(ValueError):
                chunk = json.loads(payload_str)
                if isinstance(chunk, dict):
                    yield chunk


def read_attachment_base64(
    att: Attachment,
    *,
    cache: dict[tuple[str, int, int], str] | None = None,
) -> tuple[str | None, str | None]:
    """Validate and base64-encode a local attachment file, returning `(b64_data, error_note)`."""
    if att.mime_type not in ALLOWED_ATTACHMENT_MIME_TYPES:
        return None, f"[btr] skipped attachment with unsupported mime_type {att.mime_type!r}"
    path = Path(att.path)
    try:
        if not path.is_file():
            return None, f"[btr] attachment is not a regular file: {att.path}"
        st = path.stat()
        size = st.st_size
        if size <= 0 or size > MAX_ATTACHMENT_BYTES:
            return None, f"[btr] attachment {att.path} size {size} bytes out of allowed range"
        cache_key = (str(path), st.st_mtime_ns, size)
        if cache is not None and cache_key in cache:
            return cache[cache_key], None
        raw = path.read_bytes()
    except OSError as exc:
        return None, f"[btr] could not read attachment {att.path}: {exc}"
    b64 = base64.b64encode(raw).decode("ascii")
    if cache is not None:
        cache[cache_key] = b64
    return b64, None
