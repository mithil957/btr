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
from .registry import ProviderFactory, create_provider, create_shell, resolve_provider_name
from .session import Session, SessionStore, new_session_id, session_dir_for, validate_session_id
from .types import ProviderKind

__all__ = ["SessionRuntime"]


class SessionRuntime:
    """Lifecycle wrapper with deterministic `AsyncExitStack` cleanup and lazy session materialization.

    For new sessions created via `SessionRuntime.pending()`, a `session_id` is generated upfront
    (for display in the REPL banner), while `<home>/sessions/<id>` and the `memory.db` row are
    deferred until the first prompt is submitted via `run_turn()`.
    """

    def __init__(
        self,
        *,
        store: SessionStore,
        session_id: str,
        config: Config,
        shell: ShellExecutor,
        provider: Provider,
        session: Session | None = None,
        provider_factory: ProviderFactory | None = None,
        injected_provider: bool = False,
        pending_title: str = "",
        resumed: bool = False,
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        self.store = store
        self.home = store.home
        self.session_id = validate_session_id(session_id)
        self._pending_config = config
        self._pending_title = pending_title
        self.shell = shell
        self.provider = provider
        self.provider_factory = provider_factory
        self._injected_provider = injected_provider
        self.resumed = resumed
        self._extra_env: dict[str, str] = dict(extra_env) if extra_env else {}
        self._session: Session | None = session
        self._engine: TurnEngine | None = (
            TurnEngine(session=session, provider=provider, shell=shell, extra_env=self._extra_env)
            if session is not None
            else None
        )
        self._stack = contextlib.AsyncExitStack()
        self._closed = False
        if session is not None:
            self._stack.callback(session.close)

    @classmethod
    def _build_provider(
        cls,
        *,
        home: Path,
        config: Config,
        shell: ShellExecutor,
        provider_factory: ProviderFactory | None,
        provider: Provider | None,
        shell_name: str | None = None,
    ) -> tuple[Provider, Config]:
        if provider is not None:
            return provider, config
        effective_shell_name = shell_name if shell_name else shell.shell_name
        if provider_factory is not None:
            return provider_factory(home=home, config=config, shell_name=effective_shell_name), config
        resolved_name = resolve_provider_name(config.provider.value)
        updated_cfg = config
        with contextlib.suppress(ValueError):
            updated_cfg = config.with_overrides(provider=ProviderKind(resolved_name))
        built = create_provider(resolved_name, home=home, config=updated_cfg, shell_name=effective_shell_name)
        return built, updated_cfg

    @classmethod
    def pending(
        cls,
        *,
        store: SessionStore,
        config: Config | None = None,
        session_id: str | None = None,
        shell: ShellExecutor | None = None,
        provider_factory: ProviderFactory | None = None,
        provider: Provider | None = None,
        title: str = "",
    ) -> SessionRuntime:
        """Prepare a lazy new session (validating shell/provider upfront, zero disk/DB writes yet)."""
        sid = validate_session_id(session_id) if session_id is not None else new_session_id()
        cfg = config if config is not None else load_config(store.home)
        if cfg.workdir is None:
            cfg = cfg.with_overrides(workdir=str(Path.cwd().resolve()))
        resolved_shell = shell if shell is not None else create_shell(cfg.shell.value, validate=True)
        resolved_shell.validate()
        built_provider, final_cfg = cls._build_provider(
            home=store.home,
            config=cfg,
            shell=resolved_shell,
            provider_factory=provider_factory,
            provider=provider,
        )
        return cls(
            store=store,
            session_id=sid,
            config=final_cfg,
            shell=resolved_shell,
            provider=built_provider,
            session=None,
            provider_factory=provider_factory,
            injected_provider=(provider is not None and provider_factory is None),
            pending_title=title,
            resumed=False,
        )

    @classmethod
    def from_session(
        cls,
        *,
        store: SessionStore,
        session: Session,
        shell: ShellExecutor | None = None,
        provider_factory: ProviderFactory | None = None,
        provider: Provider | None = None,
        resumed: bool | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> SessionRuntime:
        """Bind an already-locked Ring 2 `Session` to a validated shell, provider, and `TurnEngine`."""
        try:
            resolved_shell = shell if shell is not None else create_shell(session.config.shell.value, validate=True)
            resolved_shell.validate()
            prompt_shell_name = provider_shell_name_for_session(session, resolved_shell)
            built_provider, final_cfg = cls._build_provider(
                home=store.home,
                config=session.config,
                shell=resolved_shell,
                provider_factory=provider_factory,
                provider=provider,
                shell_name=prompt_shell_name,
            )
            if final_cfg != session.config:
                session.update_config(provider=final_cfg.provider)
            if session.meta.provider != built_provider.name or session.meta.shell != resolved_shell.shell_name:
                session.update_meta(provider=built_provider.name, shell=resolved_shell.shell_name)
                session.sync_memory_session()
            return cls(
                store=store,
                session_id=session.session_id,
                config=session.config,
                shell=resolved_shell,
                provider=built_provider,
                session=session,
                provider_factory=provider_factory,
                injected_provider=(provider is not None and provider_factory is None),
                resumed=session.resumed if resumed is None else resumed,
                extra_env=extra_env,
            )
        except BaseException:
            session.close()
            raise

    @classmethod
    def open(
        cls,
        *,
        store: SessionStore,
        session_id: str,
        config_overrides: dict[str, Any] | None = None,
        shell: ShellExecutor | None = None,
        provider_factory: ProviderFactory | None = None,
        provider: Provider | None = None,
    ) -> SessionRuntime:
        """Lock and open an existing session via Ring 2 `SessionStore.open()`, then attach shell & provider."""
        # Validate explicit shell override before acquiring the session lock if provided.
        if shell is not None:
            shell.validate()
        elif config_overrides and config_overrides.get("shell") is not None:
            create_shell(str(config_overrides["shell"]), validate=True)
        session = store.open(session_id, config_overrides=config_overrides)
        return cls.from_session(
            store=store,
            session=session,
            shell=shell,
            provider_factory=provider_factory,
            provider=provider,
            resumed=True,
        )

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
        if self._session is not None:
            return self._session.meta.model or self._session.config.model or ""
        return self._pending_config.model or ""

    @property
    def workdir(self) -> Path:
        if self._session is not None:
            return self._session.workdir
        return Path(self._pending_config.workdir or Path.cwd()).expanduser().resolve()

    @property
    def transcript_path(self) -> Path:
        if self._session is not None:
            return self._session.transcript.path
        return session_dir_for(self.home, self.session_id) / "transcript.json"

    @property
    def db_path(self) -> Path:
        return self.store.db_path

    def memory_stats(self) -> tuple[int, int]:
        if self._session is not None:
            return self._session.memory_stats()
        return self.store.memory_stats()

    def related_sessions(self, *, limit: int = 10) -> dict[str, list[dict[str, Any]]]:
        if self._session is not None:
            return self._session.related_sessions(limit=limit)
        return {"children": [], "siblings": []}

    def session_tree(self, *, limit: int = 200) -> dict[str, Any]:
        if self._session is not None:
            return self._session.session_tree(limit=limit)
        return {
            "focus_session_id": self.session_id,
            "roots": [],
            "nodes": {},
            "children": {},
            "total_nodes": 0,
            "truncated": False,
        }

    def ensure_session(self) -> Session:
        """Materialize a pending session on disk and attach a Ring 1 `TurnEngine`."""
        if self._session is None:
            sess = self.store.create(
                self._pending_config,
                session_id=self.session_id,
                title=self._pending_title,
                provider=self.provider.name,
                shell=self.shell.shell_name,
            )
            self._stack.callback(sess.close)
            self._session = sess
            self._engine = TurnEngine(
                session=sess,
                provider=self.provider,
                shell=self.shell,
                extra_env=self._extra_env,
            )
        return self._session

    async def run_turn(self, prompt: str) -> AsyncIterator[HarnessEvent]:
        """Materialize the session if pending and stream typed `HarnessEvent`s from `TurnEngine`."""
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
        """Rename the active session (or update in-memory title before first prompt)."""
        if self._session is not None:
            return session_ops.rename(self._session, title)
        clean = title.strip()
        if not clean:
            raise ValueError("session title cannot be empty")
        self._pending_title = clean
        return clean

    def set_model(self, model: str | None) -> str | None:
        """Update the active model slug (persisted if materialized, in-memory if pending)."""
        if self._session is not None:
            return session_ops.set_model(self._session, model)
        clean: str | None
        if model is None:
            clean = None
        else:
            stripped = model.strip()
            clean = None if (not stripped or stripped.lower() in ("default", "none")) else stripped
        self._pending_config = self._pending_config.with_overrides(model=clean)
        self.provider.set_model(clean)
        return clean

    def set_show_thinking(self, enabled: bool) -> None:
        """Update the `show_thinking` display preference."""
        if self._session is not None:
            self._session.update_config(show_thinking=enabled)
        else:
            self._pending_config = self._pending_config.with_overrides(show_thinking=enabled)

    def spawn_fork(
        self,
        title: str | None = None,
        *,
        preserve_cache: bool = True,
        workdir: Path | str | None = None,
        worktree: bool = False,
        worktree_branch: str | None = None,
        worktree_path: Path | str | None = None,
        copy_dirty: bool = False,
        provider: Provider | None = None,
        provider_factory: ProviderFactory | None = None,
    ) -> SessionRuntime:
        """Fork a materialized session using Ring 3 `session_ops.fork()` and the active provider factory."""
        if self._session is None:
            raise ValueError("nothing to fork yet (submit a prompt first)")
        effective_factory = provider_factory if provider_factory is not None else self.provider_factory
        if self._injected_provider and provider is None and effective_factory is None:
            raise ValueError(
                "cannot fork a SessionRuntime constructed with an injected provider without supplying "
                "`provider` or `provider_factory`"
            )
        forked_session = session_ops.fork(
            self.store,
            self._session,
            title=title,
            preserve_cache=preserve_cache,
            workdir=workdir,
            worktree=worktree,
            worktree_branch=worktree_branch,
            worktree_path=worktree_path,
            copy_dirty=copy_dirty,
        )
        return SessionRuntime.from_session(
            store=self.store,
            session=forked_session,
            shell=self.shell,
            provider_factory=effective_factory,
            provider=provider,
            resumed=False,
        )

    async def aclose(self, *, cleanup: bool | None = None) -> None:
        """Deterministically close/clean up provider and release session lock + store."""
        if self._closed:
            return
        self._closed = True
        do_cleanup = self.config.cleanup_sessions if cleanup is None else cleanup
        try:
            if do_cleanup:
                await self.provider.cleanup()
            else:
                await self.provider.close()
        finally:
            await self._stack.aclose()

    async def __aenter__(self) -> SessionRuntime:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()
