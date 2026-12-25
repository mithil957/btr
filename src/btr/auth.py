"""Credential resolution for `btr` direct HTTP providers (env vars -> `~/.btr/auth.json`).

Never logs, prints, or embeds raw API keys into exceptions.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import btr_home, write_bytes_atomic

__all__ = [
    "PROVIDER_AUTH_KEYS",
    "PROVIDER_ENV_VARS",
    "auth_file_path",
    "load_auth_store",
    "redact_secret",
    "resolve_api_key",
    "save_auth_store",
]

PROVIDER_ENV_VARS: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "meta": ("META_API_KEY", "META_MODEL_API_KEY"),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "mimo": ("MIMO_API_KEY", "XIAOMI_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY"),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY"),
}

PROVIDER_AUTH_KEYS: dict[str, tuple[str, ...]] = {
    "anthropic": ("anthropic",),
    "meta": ("meta",),
    "deepseek": ("deepseek",),
    "mimo": ("mimo", "xiaomi"),
    "openai": ("openai",),
    "gemini": ("gemini", "google"),
    "google": ("google", "gemini"),
}


def auth_file_path(home: Path | None = None) -> Path:
    """Return the path to `btr`'s credential file (`~/.btr/auth.json` or `$BTR_HOME/auth.json`)."""
    return btr_home(home) / "auth.json"


def _extract_key_value(entry: Any) -> str | None:
    if isinstance(entry, str):
        val = entry.strip()
        return val if val else None
    if isinstance(entry, Mapping):
        for field in ("key", "api_key", "apiKey", "token"):
            raw = entry.get(field)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return None


def load_auth_store(home: Path | None = None) -> dict[str, Any]:
    """Read `<home>/auth.json` safely, returning `{}` if absent or unreadable."""
    path = auth_file_path(home)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def save_auth_store(data: Mapping[str, Any], *, home: Path | None = None) -> Path:
    """Atomically write `<home>/auth.json` and enforce `0600` owner-only permissions on POSIX."""
    path = auth_file_path(home)
    raw = (json.dumps(dict(data), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    write_bytes_atomic(path, raw)
    if os.name != "nt":
        os.chmod(path, 0o600)
    return path


def resolve_api_key(
    provider_name: str,
    *,
    explicit: str | None = None,
    home: Path | None = None,
    extra_env_vars: Sequence[str] = (),
) -> str | None:
    """Resolve an API key using strict precedence: explicit arg -> env vars -> `<home>/auth.json`."""
    if explicit is not None:
        trimmed = explicit.strip()
        return trimmed if trimmed else None

    norm = provider_name.strip().lower()
    env_candidates: list[str] = []
    if norm:
        env_candidates.append(f"BTR_{norm.upper().replace('-', '_')}_API_KEY")
    env_candidates.extend(PROVIDER_ENV_VARS.get(norm, ()))
    env_candidates.extend(extra_env_vars)

    seen_env: set[str] = set()
    for var in env_candidates:
        if not var or var in seen_env:
            continue
        seen_env.add(var)
        val = os.environ.get(var)
        if val and val.strip():
            return val.strip()

    store = load_auth_store(home)
    if not store:
        return None
    for key_name in PROVIDER_AUTH_KEYS.get(norm, (norm,)):
        if key_name in store:
            extracted = _extract_key_value(store[key_name])
            if extracted:
                return extracted
    return None


def redact_secret(text: str, secret: str | None) -> str:
    """Replace any occurrence of *secret* inside *text* with `[REDACTED]`."""
    if not secret or len(secret) < 4:
        return text
    return text.replace(secret, "[REDACTED]")
