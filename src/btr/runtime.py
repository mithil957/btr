"""Thin `SessionRuntime` context manager composing Ring 1 (`TurnEngine`), Ring 2 (`Session`), and Registries."""
from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

from . import session_ops
from .config import Config, load_config
from .engine import TurnEngine, provider_shell_name_for_session
from .events import HarnessEvent
from .protocols import Provider, ShellExecutor
from .readonly_shell import WorkspaceSandboxShellExecutor
from .registry import ProviderFactory, create_provider, create_shell, resolve_provider_name
from .session import Session, SessionStore, new_session_id, session_dir_for, validate_session_id
from .types import ProviderKind, SandboxMode

__all__ = ["SessionRuntime"]


class SessionRuntime:
    """Lifecycle wrapper with deterministic `AsyncExitStack` cleanup and lazy session materialization."""

    def __init__(
        self, *, store: SessionStore, session_id: str, config: Config, shell: ShellExecutor, provider: Provider,
        session: Session | None = None, provider_factory: ProviderFactory | None = None,
        injected_provider: bool = False, pending_title: str = "", resumed: bool = False,
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        self.store, self.home = store, store.home
        self.session_id = validate_session_id(session_id)
        self._pending_config, self._pending_title = config, pending_title
        self.shell, self.provider, self.provider_factory = shell, provider, provider_factory
        self._injected_provider, self.resumed = injected_provider, resumed
        self._extra_env: dict[str, str] = dict(extra_env) if extra_env else {}
        self._session = session
        self._engine = TurnEngine(session=session, provider=provider, shell=shell, extra_env=self._extra_env) if session is not None else None
        self._stack = contextlib.AsyncExitStack()
        self._closed = False
        if session is not None:
            self._stack.callback(session.close)

    @classmethod
    def _build_provider(cls, *, home: Path, config: Config, shell: ShellExecutor, provider_factory: ProviderFactory | None, provider: Provider | None, shell_name: str | None = None) -> tuple[Provider, Config]:
        if provider is not None:
            return provider, config
        sh_name = shell_name or shell.shell_name
        if provider_factory is not None:
            return provider_factory(home=home, config=config, shell_name=sh_name), config
        resolved = resolve_provider_name(config.provider.value)
        updated_cfg = config
        with contextlib.suppress(ValueError):
            updated_cfg = config.with_overrides(provider=ProviderKind(resolved))
        return create_provider(resolved, home=home, config=updated_cfg, shell_name=sh_name), updated_cfg

    @classmethod
    def _resolve_shell(cls, *, home: Path, session_id: str, config: Config, shell: ShellExecutor | None) -> ShellExecutor:
        if shell is not None:
            shell.validate()
            return shell
        if config.sandbox == SandboxMode.WORKSPACE_RW:
            sbx = WorkspaceSandboxShellExecutor(home=home, session_dir=session_dir_for(home, session_id), workdir=Path(config.workdir or Path.cwd()).expanduser().resolve())
            sbx.validate()
            return sbx
        resolved = create_shell(config.shell.value, validate=True)
        resolved.validate()
        return resolved

    @classmethod
    def pending(
        cls, *, store: SessionStore, config: Config | None = None, session_id: str | None = None,
        shell: ShellExecutor | None = None, provider_factory: ProviderFactory | None = None,
        provider: Provider | None = None, title: str = "",
    ) -> SessionRuntime:
        sid = validate_session_id(session_id) if session_id is not None else new_session_id()
        cfg = config if config is not None else load_config(store.home)
        if cfg.workdir is None:
            cfg = cfg.with_overrides(workdir=str(Path.cwd().resolve()))
        resolved_shell = cls._resolve_shell(home=store.home, session_id=sid, config=cfg, shell=shell)
        built_provider, final_cfg = cls._build_provider(home=store.home, config=cfg, shell=resolved_shell, provider_factory=provider_factory, provider=provider)
        return cls(store=store, session_id=sid, config=final_cfg, shell=resolved_shell, provider=built_provider, provider_factory=provider_factory, injected_provider=(provider is not None and provider_factory is None), pending_title=title)

    @classmethod
    def from_session(
        cls, *, store: SessionStore, session: Session, shell: ShellExecutor | None = None,
        provider_factory: ProviderFactory | None = None, provider: Provider | None = None,
        resumed: bool | None = None, extra_env: Mapping[str, str] | None = None,
    ) -> SessionRuntime:
        try:
            resolved_shell = cls._resolve_shell(home=store.home, session_id=session.session_id, config=session.config, shell=shell)
            built_provider, final_cfg = cls._build_provider(home=store.home, config=session.config, shell=resolved_shell, provider_factory=provider_factory, provider=provider, shell_name=provider_shell_name_for_session(session, resolved_shell))
            if final_cfg != session.config:
                session.update_config(provider=final_cfg.provider)
            if session.meta.provider != built_provider.name or session.meta.shell != resolved_shell.shell_name:
                session.update_meta(provider=built_provider.name, shell=resolved_shell.shell_name)
                session.sync_memory_session()
            return cls(store=store, session_id=session.session_id, config=session.config, shell=resolved_shell, provider=built_provider, session=session, provider_factory=provider_factory, injected_provider=(provider is not None and provider_factory is None), resumed=session.resumed if resumed is None else resumed, extra_env=extra_env)
        except BaseException:
            session.close()
            raise

    @classmethod
    def open(
        cls, *, store: SessionStore, session_id: str, config_overrides: dict[str, Any] | None = None,
        shell: ShellExecutor | None = None, provider_factory: ProviderFactory | None = None, provider: Provider | None = None,
    ) -> SessionRuntime:
        if shell is not None:
            shell.validate()
        elif config_overrides and config_overrides.get("shell") is not None:
            create_shell(str(config_overrides["shell"]), validate=True)
        return cls.from_session(store=store, session=store.open(session_id, config_overrides=config_overrides), shell=shell, provider_factory=provider_factory, provider=provider, resumed=True)

    @property
    def is_materialized(self) -> bool:
        return self._session is not None

    @property
    def session(self) -> Session | None:
        return self._session

    @property
    def engine(self) -> TurnEngine | None:
        return self._engine

    @property
    def config(self) -> Config:
        return self._session.config if self._session is not None else self._pending_config

    @property
    def title(self) -> str:
        return self._session.meta.title if self._session is not None else self._pending_title

    @property
    def parent_id(self) -> str:
        return self._session.meta.parent_id if self._session is not None else ""

    @property
    def model(self) -> str:
        return (self._session.meta.model or self._session.config.model or "") if self._session is not None else (self._pending_config.model or "")

    @property
    def workdir(self) -> Path:
        return self._session.workdir if self._session is not None else Path(self._pending_config.workdir or Path.cwd()).expanduser().resolve()

    @property
    def transcript_path(self) -> Path:
        return self._session.transcript.path if self._session is not None else (session_dir_for(self.home, self.session_id) / "transcript.json")

    @property
    def db_path(self) -> Path:
        return self.store.db_path

    def memory_stats(self) -> tuple[int, int]:
        return self._session.memory_stats() if self._session is not None else self.store.memory_stats()

    def related_sessions(self, *, limit: int = 10) -> dict[str, list[dict[str, Any]]]:
        return self._session.related_sessions(limit=limit) if self._session is not None else {"children": [], "siblings": []}

    def session_tree(self, *, limit: int = 200) -> dict[str, Any]:
        if self._session is not None:
            return self._session.session_tree(limit=limit)
        return {"focus_session_id": self.session_id, "roots": [], "nodes": {}, "children": {}, "total_nodes": 0, "truncated": False}

    def ensure_session(self) -> Session:
        if self._session is None:
            sess = self.store.create(self._pending_config, session_id=self.session_id, title=self._pending_title, provider=self.provider.name, shell=self.shell.shell_name)
            self._stack.callback(sess.close)
            self._session = sess
            self._engine = TurnEngine(session=sess, provider=self.provider, shell=self.shell, extra_env=self._extra_env)
        return self._session

    async def run_turn(self, prompt: str) -> AsyncIterator[HarnessEvent]:
        self.ensure_session()
        assert self._engine is not None
        async for event in self._engine.run_turn(prompt):
            yield event

    def cancel(self) -> None:
        if self._engine is not None:
            self._engine.cancel()
        else:
            self.provider.cancel()
            self.shell.cancel()

    def rename(self, title: str) -> str:
        if self._session is not None:
            return session_ops.rename(self._session, title)
        if not (clean := title.strip()):
            raise ValueError("session title cannot be empty")
        self._pending_title = clean
        return clean

    def set_model(self, model: str | None) -> str | None:
        if self._session is not None:
            return session_ops.set_model(self._session, model)
        stripped = (model or "").strip()
        clean = None if (model is None or not stripped or stripped.lower() in ("default", "none")) else stripped
        self._pending_config = self._pending_config.with_overrides(model=clean)
        self.provider.set_model(clean)
        return clean

    def set_show_thinking(self, enabled: bool) -> None:
        if self._session is not None:
            self._session.update_config(show_thinking=enabled)
        else:
            self._pending_config = self._pending_config.with_overrides(show_thinking=enabled)

    def spawn_fork(
        self, title: str | None = None, *, preserve_cache: bool = True, workdir: Path | str | None = None,
        worktree: bool = False, worktree_branch: str | None = None, worktree_path: Path | str | None = None,
        copy_dirty: bool = False, provider: Provider | None = None, provider_factory: ProviderFactory | None = None,
    ) -> SessionRuntime:
        if self._session is None:
            raise ValueError("nothing to fork yet (submit a prompt first)")
        eff_factory = provider_factory if provider_factory is not None else self.provider_factory
        if self._injected_provider and provider is None and eff_factory is None:
            raise ValueError("cannot fork a SessionRuntime constructed with an injected provider without supplying `provider` or `provider_factory`")
        forked = session_ops.fork(self.store, self._session, title=title, preserve_cache=preserve_cache, workdir=workdir, worktree=worktree, worktree_branch=worktree_branch, worktree_path=worktree_path, copy_dirty=copy_dirty)
        return SessionRuntime.from_session(store=self.store, session=forked, shell=self.shell, provider_factory=eff_factory, provider=provider, resumed=False)

    async def aclose(self, *, cleanup: bool | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await (self.provider.cleanup() if (self.config.cleanup_sessions if cleanup is None else cleanup) else self.provider.close())
        finally:
            await self._stack.aclose()

    async def __aenter__(self) -> SessionRuntime:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()
