"""Configuration and filesystem layout for btr (~/.btr or $BTR_HOME)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "provider": "auto",           # "auto" (agy on POSIX, copilot on Windows), "agy", or "copilot"
    "shell": "auto",              # "auto" (bash on POSIX, pwsh/powershell on Windows), "bash", "pwsh", "powershell"
    "model": None,                # None inherits the active provider default model
    "reasoning_effort": None,     # Optional reasoning effort for providers that support it (e.g. copilot)
    "shell_timeout_s": 120,
    "tool_output_max_chars": 40_000,
    "max_turns": 100,             # per user prompt / headless run
    "status_line": True,
    "show_thinking": True,
    "cleanup_sessions": True,
    "cleanup_agy_sessions": True,
    "env_scrub_secrets": False,
}


def btr_home(override: str | Path | None = None) -> Path:
    """Return the btr home directory (~/.btr unless overridden by arg or $BTR_HOME)."""
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("BTR_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".btr").resolve()


def repo_root() -> Path:
    """Return the root directory of the btr repository (parent of src/btr)."""
    return Path(__file__).resolve().parents[2]


def ensure_home(home: Path | None = None) -> Path:
    """Ensure ~/.btr and its standard subdirectories exist."""
    root = btr_home(home)
    for sub in ("sessions", "tools", "agy-runtime", "copilot-runtime"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    cfg_path = root / "config.json"
    if not cfg_path.exists():
        write_json_atomic(cfg_path, DEFAULT_CONFIG)
    return root


def memory_db_path(home: Path | None = None) -> Path:
    """Return the path to the unified SQLite memory database."""
    env = os.environ.get("BTR_MEMORY_DB")
    if env and home is None:
        return Path(env).expanduser().resolve()
    return btr_home(home) / "memory.db"


def load_config(home: Path | None = None, session_dir: Path | None = None) -> dict[str, Any]:
    """Load merged configuration: DEFAULT_CONFIG <- ~/.btr/config.json <- <session>/config.json."""
    cfg = dict(DEFAULT_CONFIG)
    root = btr_home(home)
    for path in (root / "config.json", (session_dir / "config.json") if session_dir else None):
        if path is None or not path.exists():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update(raw)
        except (OSError, ValueError):
            pass
    return cfg


def write_json_atomic(path: Path, data: Any) -> bytes:
    """Atomically write pretty-printed JSON to *path* and return the encoded bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return raw
