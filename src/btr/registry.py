"""Explicit registries for pluggable `Provider` and `ShellExecutor` backends."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Protocol

from .auth import resolve_api_key
from .config import Config
from .protocols import Provider, ShellExecutor
from .providers.agy import AgyProvider
from .providers.copilot import CopilotProvider
from .providers.gemini import GeminiHttpProvider
from .providers.openai_compat import OpenAICompatibleHttpProvider
from .shell import PosixBashExecutor, PowerShellExecutor

__all__ = [
    "PROVIDER_REGISTRY",
    "SHELL_REGISTRY",
    "ProviderFactory",
    "ShellFactory",
    "create_provider",
    "create_shell",
    "register_provider",
    "register_shell",
    "registered_providers",
    "registered_shells",
    "resolve_provider_name",
    "resolve_shell_name",
]


class ProviderFactory(Protocol):
    """Factory callable instantiating a `Provider` from runtime config."""

    def __call__(self, *, home: Path, config: Config, shell_name: str) -> Provider: ...


class ShellFactory(Protocol):
    """Factory callable instantiating a `ShellExecutor`."""

    def __call__(self) -> ShellExecutor: ...


def _make_agy_provider(*, home: Path, config: Config, shell_name: str) -> Provider:
    return AgyProvider(
        home=home,
        model=config.model,
        cleanup_sessions=config.cleanup_sessions,
        shell_name=shell_name,
        timeout_s=config.provider_timeout_s,
    )


def _make_copilot_provider(*, home: Path, config: Config, shell_name: str) -> Provider:
    return CopilotProvider(
        home=home,
        model=config.model,
        reasoning_effort=config.reasoning_effort.value if config.reasoning_effort else None,
        cleanup_sessions=config.cleanup_sessions,
        shell_name=shell_name,
        timeout_s=config.provider_timeout_s,
    )


def _make_gemini_provider(*, home: Path, config: Config, shell_name: str) -> Provider:
    return GeminiHttpProvider(
        home=home,
        model=config.model,
        reasoning_effort=config.reasoning_effort.value if config.reasoning_effort else None,
        shell_name=shell_name,
        timeout_s=config.provider_timeout_s,
    )


def _make_openai_compat_factory(provider_name: str) -> ProviderFactory:
    def _factory(*, home: Path, config: Config, shell_name: str) -> Provider:
        return OpenAICompatibleHttpProvider(
            provider_name=provider_name,
            home=home,
            model=config.model,
            reasoning_effort=config.reasoning_effort.value if config.reasoning_effort else None,
            shell_name=shell_name,
            timeout_s=config.provider_timeout_s,
        )

    return _factory


def _make_bash_shell() -> ShellExecutor:
    return PosixBashExecutor()


def _make_pwsh_shell() -> ShellExecutor:
    return PowerShellExecutor(shutil.which("pwsh") or "pwsh")


def _make_powershell_shell() -> ShellExecutor:
    return PowerShellExecutor(shutil.which("powershell") or "powershell")


PROVIDER_REGISTRY: dict[str, ProviderFactory] = {
    "agy": _make_agy_provider,
    "copilot": _make_copilot_provider,
    "gemini": _make_gemini_provider,
    "meta": _make_openai_compat_factory("meta"),
    "deepseek": _make_openai_compat_factory("deepseek"),
    "mimo": _make_openai_compat_factory("mimo"),
    "openai": _make_openai_compat_factory("openai"),
}

SHELL_REGISTRY: dict[str, ShellFactory] = {
    "bash": _make_bash_shell,
    "pwsh": _make_pwsh_shell,
    "powershell": _make_powershell_shell,
}

_SHELL_ALIASES: dict[str, str] = {
    "sh": "bash",
    "posix": "bash",
}


def register_provider(name: str, factory: ProviderFactory) -> None:
    """Register (or override) a named `Provider` factory."""
    key = name.strip().lower()
    if not key or key == "auto":
        raise ValueError(f"Invalid provider registry name: {name!r}")
    PROVIDER_REGISTRY[key] = factory


def register_shell(name: str, factory: ShellFactory) -> None:
    """Register (or override) a named `ShellExecutor` factory."""
    key = name.strip().lower()
    if not key or key == "auto":
        raise ValueError(f"Invalid shell registry name: {name!r}")
    SHELL_REGISTRY[key] = factory


def registered_providers() -> tuple[str, ...]:
    """Return all currently registered provider names."""
    return tuple(PROVIDER_REGISTRY.keys())


def registered_shells() -> tuple[str, ...]:
    """Return all currently registered shell executor names."""
    return tuple(SHELL_REGISTRY.keys())


def resolve_provider_name(pref: str | None = None, *, home: Path | None = None) -> str:
    """Resolve `auto` or an explicit provider name against `PROVIDER_REGISTRY`."""
    name = (pref or "auto").strip().lower()
    if name == "google" and "gemini" in PROVIDER_REGISTRY:
        return "gemini"
    if name in PROVIDER_REGISTRY:
        return name
    if name != "auto":
        allowed = ", ".join(("auto", *PROVIDER_REGISTRY))
        raise ValueError(f"Unknown provider {pref!r} (expected: {allowed})")
    if os.name == "nt":
        for cand in ("copilot", "agy"):
            if cand in PROVIDER_REGISTRY and shutil.which(cand):
                return cand
        for http_cand in ("meta", "deepseek", "gemini", "openai", "mimo"):
            if http_cand in PROVIDER_REGISTRY and resolve_api_key(http_cand, home=home):
                return http_cand
        return "copilot" if "copilot" in PROVIDER_REGISTRY else next(iter(PROVIDER_REGISTRY))
    for cand in ("agy", "copilot"):
        if cand in PROVIDER_REGISTRY and shutil.which(cand):
            return cand
    for http_cand in ("gemini", "meta", "deepseek", "openai", "mimo"):
        if http_cand in PROVIDER_REGISTRY and resolve_api_key(http_cand, home=home):
            return http_cand
    return "agy" if "agy" in PROVIDER_REGISTRY else next(iter(PROVIDER_REGISTRY))


def create_provider(
    pref: str | None = None,
    *,
    home: Path,
    config: Config,
    shell_name: str,
) -> Provider:
    """Instantiate a `Provider` via `PROVIDER_REGISTRY`."""
    resolved = resolve_provider_name(pref if pref is not None else config.provider.value, home=home)
    return PROVIDER_REGISTRY[resolved](home=home, config=config, shell_name=shell_name)


def resolve_shell_name(pref: str | None = None) -> str:
    """Resolve `auto` or an explicit shell name/alias against `SHELL_REGISTRY`."""
    raw = (pref or "auto").strip().lower()
    name = _SHELL_ALIASES.get(raw, raw)
    if name in SHELL_REGISTRY:
        return name
    if name != "auto":
        allowed = ", ".join(("auto", *SHELL_REGISTRY))
        raise ValueError(f"Unknown shell {pref!r} (expected: {allowed})")
    if os.name == "nt":
        if shutil.which("pwsh"):
            return "pwsh"
        if shutil.which("powershell"):
            return "powershell"
        return "pwsh"
    return "bash"


def create_shell(pref: str | None = None, *, validate: bool = True) -> ShellExecutor:
    """Instantiate (and optionally validate) a `ShellExecutor` via `SHELL_REGISTRY`."""
    resolved = resolve_shell_name(pref)
    executor = SHELL_REGISTRY[resolved]()
    if validate:
        executor.validate()
    return executor
