# Contributing to `btr`

This document defines the coding standards for humans and AI agents contributing to `btr`.

## Runtime & Tooling Contract

- **Python version:** `>=3.13` (`requires-python = ">=3.13"`).
- **Lean pure-Python core dependencies (`httpx`, `rich`, `PyYAML`):** Keep the LLM loop minimal and avoid heavy C-extension libraries (`pillow`, `numpy`, etc.) so container installs via `uv` remain sub-second. Direct HTTP providers lazily import `httpx` so CLI tools (`mem`, `ctx`, `view`, `toolbox`, `acp`) pay zero HTTP import cost on startup. Use `yaml.safe_load` for YAML parsing and `rich` for compact terminal Markdown rendering (preserving untrusted escape sanitization at the boundary).
- **Dev dependencies:** Managed via PEP 735 `[dependency-groups] dev` (`ruff`, `ty`, `pytest`, `types-PyYAML`) and run through `uv`:

```bash
uv sync --python 3.13
uv run ruff check
uv run ty check
uv run pytest
```

All three checks must pass cleanly before committing. Do not add `# type: ignore` comments in `src/btr/` — fix the type boundary or `Protocol` instead.

## Modern Python 3.13 Conventions

1. **Typed domain models over untyped dicts/tuples:**
   - Use `@dataclass(slots=True, frozen=True, kw_only=True)` for immutable records (`Config`, `SessionMeta`, `EventRecord`, `TranscriptItem` variants, `HarnessEvent` variants).
   - Use `enum.StrEnum` for fixed string domains (`ProviderKind`, `ShellKind`, `SessionStatus`, `EventType`).
   - Use PEP 695 `type` aliases (`type TranscriptItem = ...`, `type HarnessEvent = ...`) for sum types.
2. **Explicit interfaces & exhaustiveness:**
   - Define structural interfaces in `src/btr/protocols.py` with `typing.Protocol` instead of `hasattr()` duck-typing.
   - Use `match`/`case` with `typing.assert_never()` when handling sum types so new variants trigger static type errors everywhere they need handling.
   - Use `typing.Self` for `@classmethod` constructors and fluent methods.
3. **Never use falsy `or` fallbacks for numeric or boolean values:**
   - Always check `if val is None:`. `0` is a valid value for `max_turns` and `tool_output_max_chars`.
   - When validating integers from external JSON/TOML, explicitly reject `bool` (`isinstance(v, bool)` is `True` for `int`).
4. **Modern stdlib idioms:**
   - `importlib.resources.files("btr")` for packaged assets (never `Path(__file__).parents[N]` repo-root hacks).
   - `tomllib` for configuration files (`config.toml`).
   - `datetime.datetime.now(datetime.UTC)` and `datetime.fromisoformat()` for UTC timestamps.
   - `contextlib.ExitStack` / `AsyncExitStack` for deterministic resource and lock cleanup.
   - `tempfile.NamedTemporaryFile(dir=path.parent, delete=False)` + `os.replace()` for atomic writes.
5. **Untrusted input boundaries:**
   - Treat `transcript.json`, external `TOOL.md` files, provider stdout JSON, and CLI session IDs as untrusted external input. Validate once at the boundary into typed domain objects.

## Testing Expectations

- Every bug fix must add a regression test under `tests/`.
- Keep the default test suite fast and offline (`uv run pytest`). Live provider smoke tests (`test_agy_live.py`, `test_copilot_live.py`) remain opt-in via environment flags.
