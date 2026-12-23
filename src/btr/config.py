"""Typed TOML configuration and filesystem layout for btr (~/.btr or $BTR_HOME)."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

from .types import ProviderKind, ReasoningEffort, ShellKind

_SHELL_ALIASES: dict[str, ShellKind] = {
    "auto": ShellKind.AUTO,
    "bash": ShellKind.BASH,
    "sh": ShellKind.BASH,
    "posix": ShellKind.BASH,
    "pwsh": ShellKind.PWSH,
    "powershell": ShellKind.POWERSHELL,
}


def _require_int(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _parse_provider(value: Any) -> ProviderKind:
    if isinstance(value, ProviderKind):
        return value
    if not isinstance(value, str):
        raise ValueError(f"provider must be a string, got {value!r}")
    norm = value.strip().lower()
    try:
        return ProviderKind(norm)
    except ValueError as exc:
        allowed = ", ".join(p.value for p in ProviderKind)
        raise ValueError(f"Unknown provider {value!r} (expected: {allowed})") from exc


def _parse_shell(value: Any) -> ShellKind:
    if isinstance(value, ShellKind):
        return value
    if not isinstance(value, str):
        raise ValueError(f"shell must be a string, got {value!r}")
    norm = value.strip().lower()
    resolved = _SHELL_ALIASES.get(norm)
    if resolved is None:
        allowed = ", ".join(s.value for s in ShellKind)
        raise ValueError(f"Unknown shell {value!r} (expected: {allowed})")
    return resolved


def _parse_optional_str(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None, got {value!r}")
    stripped = value.strip()
    return stripped if stripped else None


def _parse_reasoning_effort(value: Any) -> ReasoningEffort | None:
    if value is None:
        return None
    if isinstance(value, ReasoningEffort):
        return value
    if not isinstance(value, str):
        raise ValueError(f"reasoning_effort must be a string or None, got {value!r}")
    norm = value.strip().lower()
    if not norm:
        return None
    try:
        return ReasoningEffort(norm)
    except ValueError as exc:
        allowed = ", ".join(r.value for r in ReasoningEffort)
        raise ValueError(f"Unknown reasoning_effort {value!r} (expected: {allowed})") from exc


@dataclass(slots=True, frozen=True, kw_only=True)
class Config:
    """Validated runtime configuration loaded from defaults <- ~/.btr/config.toml <- <session>/config.toml."""

    provider: ProviderKind = ProviderKind.AUTO
    shell: ShellKind = ShellKind.AUTO
    model: str | None = None
    reasoning_effort: ReasoningEffort | None = None
    workdir: str | None = None
    export_dir: str | None = None
    shell_timeout_s: int = 120
    provider_timeout_s: int = 600
    tool_output_max_chars: int = 40_000
    max_turns: int = 100
    status_line: bool = True
    show_thinking: bool = True
    cleanup_sessions: bool = True
    env_scrub_secrets: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", _parse_provider(self.provider))
        object.__setattr__(self, "shell", _parse_shell(self.shell))
        object.__setattr__(self, "model", _parse_optional_str("model", self.model))
        object.__setattr__(self, "reasoning_effort", _parse_reasoning_effort(self.reasoning_effort))
        object.__setattr__(self, "workdir", _parse_optional_str("workdir", self.workdir))
        object.__setattr__(self, "export_dir", _parse_optional_str("export_dir", self.export_dir))
        object.__setattr__(self, "shell_timeout_s", _require_int("shell_timeout_s", self.shell_timeout_s, minimum=1))
        object.__setattr__(
            self, "provider_timeout_s", _require_int("provider_timeout_s", self.provider_timeout_s, minimum=1)
        )
        object.__setattr__(
            self,
            "tool_output_max_chars",
            _require_int("tool_output_max_chars", self.tool_output_max_chars, minimum=0),
        )
        object.__setattr__(self, "max_turns", _require_int("max_turns", self.max_turns, minimum=0))
        object.__setattr__(self, "status_line", _require_bool("status_line", self.status_line))
        object.__setattr__(self, "show_thinking", _require_bool("show_thinking", self.show_thinking))
        object.__setattr__(self, "cleanup_sessions", _require_bool("cleanup_sessions", self.cleanup_sessions))
        object.__setattr__(self, "env_scrub_secrets", _require_bool("env_scrub_secrets", self.env_scrub_secrets))

    def with_overrides(self, **changes: Any) -> Self:
        """Return a new validated `Config` with the specified fields replaced."""
        return replace(self, **changes)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, base: Config | None = None) -> Self:
        """Overlay fields explicitly present in *raw* onto *base* (preserving explicit zeros)."""
        cur = base if base is not None else cls()
        updates: dict[str, Any] = {}
        for key in (
            "provider",
            "shell",
            "model",
            "reasoning_effort",
            "workdir",
            "export_dir",
            "shell_timeout_s",
            "provider_timeout_s",
            "tool_output_max_chars",
            "max_turns",
            "status_line",
            "show_thinking",
            "cleanup_sessions",
            "env_scrub_secrets",
        ):
            if key in raw:
                updates[key] = raw[key]
        return cls(
            provider=updates.get("provider", cur.provider),
            shell=updates.get("shell", cur.shell),
            model=updates.get("model", cur.model),
            reasoning_effort=updates.get("reasoning_effort", cur.reasoning_effort),
            workdir=updates.get("workdir", cur.workdir),
            export_dir=updates.get("export_dir", cur.export_dir),
            shell_timeout_s=updates.get("shell_timeout_s", cur.shell_timeout_s),
            provider_timeout_s=updates.get("provider_timeout_s", cur.provider_timeout_s),
            tool_output_max_chars=updates.get("tool_output_max_chars", cur.tool_output_max_chars),
            max_turns=updates.get("max_turns", cur.max_turns),
            status_line=updates.get("status_line", cur.status_line),
            show_thinking=updates.get("show_thinking", cur.show_thinking),
            cleanup_sessions=updates.get("cleanup_sessions", cur.cleanup_sessions),
            env_scrub_secrets=updates.get("env_scrub_secrets", cur.env_scrub_secrets),
        )


_KNOWN_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "provider",
        "shell",
        "model",
        "reasoning_effort",
        "workdir",
        "export_dir",
        "shell_timeout_s",
        "provider_timeout_s",
        "tool_output_max_chars",
        "max_turns",
        "status_line",
        "show_thinking",
        "cleanup_sessions",
        "env_scrub_secrets",
    }
)


def _toml_value(value: bool | int | str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def dumps_config_toml(cfg: Config, *, comment_none: bool = True) -> str:
    """Serialize *cfg* as flat, commented TOML readable by stdlib `tomllib`."""
    entries: list[tuple[str, bool | int | str | None, str]] = [
        ("provider", cfg.provider.value, "auto | agy | copilot | gemini | meta | deepseek | mimo | openai"),
        ("shell", cfg.shell.value, "auto | bash | pwsh | powershell"),
        ("model", cfg.model, "provider default when omitted or empty"),
        ("reasoning_effort", cfg.reasoning_effort.value if cfg.reasoning_effort else None, "none | minimal | low | medium | high | xhigh | max"),
        ("workdir", cfg.workdir, "session working directory (session config only)"),
        ("export_dir", cfg.export_dir, "default directory for REPL /export Markdown files"),
        ("shell_timeout_s", cfg.shell_timeout_s, "default per-command shell timeout in seconds (>= 1)"),
        ("provider_timeout_s", cfg.provider_timeout_s, "per-turn provider timeout in seconds (>= 1)"),
        ("tool_output_max_chars", cfg.tool_output_max_chars, "middle-truncation limit (0 disables truncation)"),
        ("max_turns", cfg.max_turns, "max turns per prompt (0 stops immediately)"),
        ("status_line", cfg.status_line, "append 1-line token/cache/time meter after each turn"),
        ("show_thinking", cfg.show_thinking, "display dimmed reasoning summaries on stderr"),
        ("cleanup_sessions", cfg.cleanup_sessions, "clean up ephemeral backend sessions on exit"),
        ("env_scrub_secrets", cfg.env_scrub_secrets, "strip *KEY*/*SECRET*/*TOKEN* vars from shell env"),
    ]
    lines = ["# btr configuration (TOML)"]
    for key, val, comment in entries:
        if val is None:
            if key == "workdir":
                continue
            if comment_none:
                lines.append(f'# {key} = ""  # {comment}')
            else:
                lines.append(f'{key} = ""  # {comment}')
        else:
            lines.append(f"{key} = {_toml_value(val)}  # {comment}")
    return "\n".join(lines) + "\n"


def btr_home(override: str | Path | None = None) -> Path:
    """Return the btr home directory (~/.btr unless overridden by arg or $BTR_HOME)."""
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("BTR_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".btr").resolve()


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
    raw = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return write_bytes_atomic(path, raw)


def save_config(path: Path, cfg: Config, *, comment_none: bool = True) -> bytes:
    """Atomically write *cfg* to a `config.toml` file."""
    raw = dumps_config_toml(cfg, comment_none=comment_none).encode("utf-8")
    return write_bytes_atomic(path, raw)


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
    if env and home is None:
        return Path(env).expanduser().resolve()
    return btr_home(home) / "memory.db"


def load_config(home: Path | None = None, session_dir: Path | None = None) -> Config:
    """Load merged configuration: Config() <- ~/.btr/config.toml <- <session>/config.toml.

    Legacy `v0.1` `config.json` files are intentionally ignored.
    """
    cfg = Config()
    root = btr_home(home)
    paths: list[Path] = [root / "config.toml"]
    if session_dir is not None:
        paths.append(session_dir / "config.toml")

    for path in paths:
        if not path.is_file():
            continue
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise ValueError(f"Failed to parse config file {path}: {exc}") from exc
        unknown = sorted(k for k in raw if k not in _KNOWN_CONFIG_KEYS)
        if unknown:
            print(
                f"btr: warning: unknown config key(s) in {path}: {', '.join(unknown)}",
                file=sys.stderr,
            )
        try:
            cfg = Config.from_mapping(raw, base=cfg)
        except ValueError as exc:
            raise ValueError(f"Invalid config in {path}: {exc}") from exc
    return cfg
