"""Explicit registries for pluggable `Provider` and `ShellExecutor` backends."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Protocol

from .auth import resolve_api_key
from .config import Config
from .protocols import Provider, ShellExecutor
from .providers.agy import AgyProvider
from .providers.anthropic import AnthropicHttpProvider
from .providers.copilot import CopilotProvider
from .providers.gemini import GeminiHttpProvider
from .providers.openai_compat import OpenAICompatibleHttpProvider
from .shell import PosixBashExecutor, PowerShellExecutor

__all__ = [
    "PROVIDER_REGISTRY", "SHELL_REGISTRY", "ProviderFactory", "ShellFactory",
    "create_provider", "create_shell", "register_provider", "register_shell",
    "registered_providers", "registered_shells", "resolve_provider_name", "resolve_shell_name",
]


class ProviderFactory(Protocol):
    def __call__(self, *, home: Path, config: Config, shell_name: str) -> Provider: ...


class ShellFactory(Protocol):
    def __call__(self) -> ShellExecutor: ...


def _provider_factory(cls: type[Any], *, pass_reasoning: bool = True, pass_cleanup: bool = False, extra: dict[str, Any] | None = None) -> ProviderFactory:
    def _factory(*, home: Path, config: Config, shell_name: str) -> Provider:
        kw: dict[str, Any] = {"home": home, "model": config.model, "shell_name": shell_name, "timeout_s": config.provider_timeout_s, **(extra or {})}
        if pass_reasoning:
            kw["reasoning_effort"] = config.reasoning_effort.value if config.reasoning_effort else None
        if pass_cleanup:
            kw["cleanup_sessions"] = config.cleanup_sessions
        return cls(**kw)

    return _factory


PROVIDER_REGISTRY: dict[str, ProviderFactory] = {
    "agy": _provider_factory(AgyProvider, pass_reasoning=False, pass_cleanup=True),
    "anthropic": _provider_factory(AnthropicHttpProvider),
    "copilot": _provider_factory(CopilotProvider, pass_cleanup=True),
    "gemini": _provider_factory(GeminiHttpProvider),
    **{p: _provider_factory(OpenAICompatibleHttpProvider, extra={"provider_name": p}) for p in ("meta", "deepseek", "mimo", "openai")},
}
SHELL_REGISTRY: dict[str, ShellFactory] = {
    "bash": PosixBashExecutor,
    "pwsh": lambda: PowerShellExecutor(shutil.which("pwsh") or "pwsh"),
    "powershell": lambda: PowerShellExecutor(shutil.which("powershell") or "powershell"),
}
_SHELL_ALIASES = {"sh": "bash", "posix": "bash"}


def register_provider(name: str, factory: ProviderFactory) -> None:
    if not (key := name.strip().lower()) or key == "auto":
        raise ValueError(f"Invalid provider registry name: {name!r}")
    PROVIDER_REGISTRY[key] = factory


def register_shell(name: str, factory: ShellFactory) -> None:
    if not (key := name.strip().lower()) or key == "auto":
        raise ValueError(f"Invalid shell registry name: {name!r}")
    SHELL_REGISTRY[key] = factory


def registered_providers() -> tuple[str, ...]:
    return tuple(PROVIDER_REGISTRY)


def registered_shells() -> tuple[str, ...]:
    return tuple(SHELL_REGISTRY)


def resolve_provider_name(pref: str | None = None, *, home: Path | None = None) -> str:
    name = (pref or "auto").strip().lower()
    if name == "google" and "gemini" in PROVIDER_REGISTRY:
        return "gemini"
    if name in PROVIDER_REGISTRY:
        return name
    if name != "auto":
        raise ValueError(f"Unknown provider {pref!r} (expected: {', '.join(('auto', *PROVIDER_REGISTRY))})")
    cli_order = ("copilot", "agy") if os.name == "nt" else ("agy", "copilot")
    http_order = ("anthropic", "meta", "deepseek", "gemini", "openai", "mimo") if os.name == "nt" else ("anthropic", "gemini", "meta", "deepseek", "openai", "mimo")
    for c in cli_order:
        if c in PROVIDER_REGISTRY and shutil.which(c):
            return c
    for c in http_order:
        if c in PROVIDER_REGISTRY and resolve_api_key(c, home=home):
            return c
    return cli_order[0] if cli_order[0] in PROVIDER_REGISTRY else next(iter(PROVIDER_REGISTRY))


def create_provider(pref: str | None = None, *, home: Path, config: Config, shell_name: str) -> Provider:
    return PROVIDER_REGISTRY[resolve_provider_name(pref if pref is not None else config.provider.value, home=home)](home=home, config=config, shell_name=shell_name)


def resolve_shell_name(pref: str | None = None) -> str:
    raw = (pref or "auto").strip().lower()
    name = _SHELL_ALIASES.get(raw, raw)
    if name in SHELL_REGISTRY:
        return name
    if name != "auto":
        raise ValueError(f"Unknown shell {pref!r} (expected: {', '.join(('auto', *SHELL_REGISTRY))})")
    if os.name == "nt":
        return "pwsh" if shutil.which("pwsh") else ("powershell" if shutil.which("powershell") else "pwsh")
    return "bash"


def create_shell(pref: str | None = None, *, validate: bool = True) -> ShellExecutor:
    executor = SHELL_REGISTRY[resolve_shell_name(pref)]()
    if validate:
        executor.validate()
    return executor
