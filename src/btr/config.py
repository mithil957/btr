"""Typed Pydantic v2 TOML configuration and filesystem layout for btr (~/.btr or $BTR_HOME)."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator

from .types import ProviderKind, ReasoningEffort, SandboxMode, ShellKind

_SHELL_ALIASES: dict[str, ShellKind] = {
    "auto": ShellKind.AUTO,
    "bash": ShellKind.BASH,
    "sh": ShellKind.BASH,
    "posix": ShellKind.BASH,
    "pwsh": ShellKind.PWSH,
    "powershell": ShellKind.POWERSHELL,
}


class Config(BaseModel):
    """Validated runtime configuration loaded from defaults <- ~/.btr/config.toml <- <session>/config.toml."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    provider: ProviderKind = ProviderKind.AUTO
    shell: ShellKind = ShellKind.AUTO
    sandbox: SandboxMode = SandboxMode.NONE
    model: str | None = None
    reasoning_effort: ReasoningEffort | None = None
    workdir: str | None = None
    export_dir: str | None = None
    shell_timeout_s: StrictInt = Field(default=120, ge=1)
    provider_timeout_s: StrictInt = Field(default=600, ge=1)
    tool_output_max_chars: StrictInt = Field(default=40_000, ge=0)
    max_turns: StrictInt = Field(default=100, ge=0)
    status_line: StrictBool = True
    show_thinking: StrictBool = True
    cleanup_sessions: StrictBool = True
    env_scrub_secrets: StrictBool = False

    @field_validator("provider", mode="before")
    @classmethod
    def _v_provider(cls, v: Any) -> ProviderKind:
        if isinstance(v, ProviderKind):
            return v
        if not isinstance(v, str):
            raise ValueError(f"provider must be a string, got {v!r}")
        try:
            return ProviderKind(v.strip().lower())
        except ValueError as exc:
            allowed = ", ".join(p.value for p in ProviderKind)
            raise ValueError(f"Unknown provider {v!r} (expected: {allowed})") from exc

    @field_validator("shell", mode="before")
    @classmethod
    def _v_shell(cls, v: Any) -> ShellKind:
        if isinstance(v, ShellKind):
            return v
        if not isinstance(v, str):
            raise ValueError(f"shell must be a string, got {v!r}")
        resolved = _SHELL_ALIASES.get(v.strip().lower())
        if resolved is None:
            allowed = ", ".join(s.value for s in ShellKind)
            raise ValueError(f"Unknown shell {v!r} (expected: {allowed})")
        return resolved

    @field_validator("sandbox", mode="before")
    @classmethod
    def _v_sandbox(cls, v: Any) -> SandboxMode:
        if isinstance(v, SandboxMode):
            return v
        if not isinstance(v, str):
            raise ValueError(f"sandbox must be a string, got {v!r}")
        try:
            return SandboxMode(v.strip().lower() or "none")
        except ValueError as exc:
            allowed = ", ".join(s.value for s in SandboxMode)
            raise ValueError(f"Unknown sandbox {v!r} (expected: {allowed})") from exc

    @field_validator("model", "workdir", "export_dir", mode="before")
    @classmethod
    def _v_opt_str(cls, v: Any) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError(f"expected string or None, got {v!r}")
        return v.strip() or None

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _v_effort(cls, v: Any) -> ReasoningEffort | None:
        if v is None or isinstance(v, ReasoningEffort):
            return v
        if not isinstance(v, str):
            raise ValueError(f"reasoning_effort must be a string or None, got {v!r}")
        norm = v.strip().lower()
        if not norm:
            return None
        try:
            return ReasoningEffort(norm)
        except ValueError as exc:
            allowed = ", ".join(r.value for r in ReasoningEffort)
            raise ValueError(f"Unknown reasoning_effort {v!r} (expected: {allowed})") from exc

    def with_overrides(self, **changes: Any) -> Self:
        """Return a new validated `Config` with the specified fields replaced."""
        return type(self).model_validate({**self.model_dump(), **changes})

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, base: Config | None = None) -> Self:
        """Overlay fields explicitly present in *raw* onto *base* (preserving explicit zeros)."""
        cur = base if base is not None else cls()
        overlay = {k: v for k, v in raw.items() if k in cls.model_fields}
        return cls.model_validate({**cur.model_dump(), **overlay})


_KNOWN_CONFIG_KEYS: frozenset[str] = frozenset(Config.model_fields)

_TOML_COMMENTS: dict[str, str] = {
    "provider": "auto | agy | anthropic | copilot | gemini | meta | deepseek | mimo | openai",
    "shell": "auto | bash | pwsh | powershell",
    "sandbox": "none | workspace-rw",
    "model": "provider default when omitted or empty",
    "reasoning_effort": "none | minimal | low | medium | high | xhigh | max",
    "workdir": "session working directory (session config only)",
    "export_dir": "default directory for REPL /export Markdown files",
    "shell_timeout_s": "default per-command shell timeout in seconds (>= 1)",
    "provider_timeout_s": "per-turn provider timeout in seconds (>= 1)",
    "tool_output_max_chars": "middle-truncation limit (0 disables truncation)",
    "max_turns": "max turns per prompt (0 stops immediately)",
    "status_line": "append 1-line token/cache/time meter after each turn",
    "show_thinking": "display dimmed reasoning summaries on stderr",
    "cleanup_sessions": "clean up ephemeral backend sessions on exit",
    "env_scrub_secrets": "strip *KEY*/*SECRET*/*TOKEN* vars from shell env",
}


def _toml_value(value: bool | int | str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def dumps_config_toml(cfg: Config, *, comment_none: bool = True) -> str:
    """Serialize *cfg* as flat, commented TOML readable by stdlib `tomllib`."""
    lines = ["# btr configuration (TOML)"]
    for key, val in cfg.model_dump(mode="json").items():
        comment = _TOML_COMMENTS.get(key, "")
        if val is None:
            if key == "workdir":
                continue
            prefix = "# " if comment_none else ""
            lines.append(f'{prefix}{key} = ""  # {comment}')
        else:
            lines.append(f"{key} = {_toml_value(val)}  # {comment}")
    return "\n".join(lines) + "\n"


def btr_home(override: str | Path | None = None) -> Path:
    """Return the btr home directory (~/.btr unless overridden by arg or $BTR_HOME)."""
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("BTR_HOME")
    return Path(env).expanduser().resolve() if env else (Path.home() / ".btr").resolve()


def write_bytes_atomic(path: Path, raw: bytes) -> bytes:
    """Atomically write *raw* bytes to *path* using a unique sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(raw)
        os.replace(tmp_path, path)
        return raw
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, data: Any) -> bytes:
    """Atomically write pretty-printed JSON to *path* and return the encoded bytes."""
    return write_bytes_atomic(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def save_config(path: Path, cfg: Config, *, comment_none: bool = True) -> bytes:
    """Atomically write *cfg* to a `config.toml` file."""
    return write_bytes_atomic(path, dumps_config_toml(cfg, comment_none=comment_none).encode("utf-8"))


def ensure_home(home: Path | None = None) -> Path:
    """Ensure ~/.btr, its standard subdirectories, and default `config.toml` exist."""
    root = btr_home(home)
    for sub in ("bin", "sessions", "tools", "agy-runtime", "copilot-runtime"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    cfg_path = root / "config.toml"
    if not cfg_path.exists():
        save_config(cfg_path, Config(), comment_none=True)
    return root


def memory_db_path(home: Path | None = None) -> Path:
    """Return the path to the unified SQLite memory database."""
    env = os.environ.get("BTR_MEMORY_DB")
    return Path(env).expanduser().resolve() if (env and home is None) else (btr_home(home) / "memory.db")


def load_toml_file(path: Path) -> dict[str, Any]:
    """Load a TOML config file strictly, raising ValueError on syntax errors or unknown keys."""
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Invalid TOML config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must decode to a TOML table")
    unknown = sorted(k for k in data if k not in _KNOWN_CONFIG_KEYS)
    if unknown:
        print(f"[btr] warning: ignoring unknown config key(s) in {path}: {', '.join(unknown)}", file=sys.stderr)
    return data


def load_config(home: Path | None = None, session_dir: Path | None = None) -> Config:
    """Load merged validated `Config`: defaults <- `<home>/config.toml` <- `<session_dir>/config.toml`."""
    cfg = Config.from_mapping(load_toml_file(btr_home(home) / "config.toml"))
    if session_dir is not None:
        session_cfg = session_dir if session_dir.suffix == ".toml" else (session_dir / "config.toml")
        cfg = Config.from_mapping(load_toml_file(session_cfg), base=cfg)
    return cfg
