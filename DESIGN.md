# `btr` Design

`btr` is a minimal Python (`>=3.13`) coding agent harness built around the Bitter Lesson — keeping the **LLM loop minimal** while using a tiny, fast-installing set of pure-Python core libraries (`httpx`, `rich`, `PyYAML`, `prompt-toolkit`) instead of brittle hand-rolled parsers:

- **Minimal prompt (~200 words)** in `src/btr/prompt.md`, packaged via `importlib.resources`.
- **One shell tool** (`bash -c` on POSIX, `pwsh`/`powershell` on Windows, or containerized `DockerShellExecutor` for benchmarks) with full output spillover to disk and middle truncation.
- **Model-editable `transcript.json`** with strict schema validation, mid-turn tail preservation, rejected-edit audit stashing, and safe rollback.
- **Lossless SQLite + FTS5 memory + offline dreaming (`~/.btr/memory.db`, schema `v3`):** archives every turn and raw tool output across `btr`, `btr-dream`, `agy`, and `copilot`, plus consolidated knowledge, JSON graph links, raw provenance citations, and file artifacts in a single loose `dreams` + `dreams_fts` table populated by OS-sandboxed `btr dream` runs (`sandbox-exec` / `bwrap` / `docker`) via host-flushed scratch staging, and queried uniformly read-only via `mem`.
- **CLI-native `toolbox`** discovering packaged built-in tools (`mem`, `toolbox`, `ctx`, `view` via private `~/.btr/bin/` shims) plus user tools in `~/.btr/tools/`.
- **Pragmatic pure-Python core dependencies (`httpx`, `rich`, `PyYAML`, `prompt-toolkit`):** Core `[project].dependencies` stays tiny and C-extension-free so container installs stay sub-second. Direct HTTP providers lazily import `httpx` so CLI subcommands (`mem`, `ctx`, `view`, `acp`) stay fast to launch, `rich` powers compact Markdown rendering, and `PyYAML` (`yaml.safe_load`) handles `TOOL.md` frontmatter and `workspace.yaml`.

---

## 3-Ring Architecture (`v0.2`)

The runtime separates core execution, storage, and workflows into three strictly layered rings (no `Agent` God Object or facade):

```text
CLI / REPL / `btr acp` / Benchmarks
  ├── Shared outer helper: btr.commands  (unified slash-command parsing & dispatch for REPL + ACP)
  └── Ring 3: session_ops        (pure workflows: rename, set_model, rewind, fork, merge, export)
        └── Ring 2: SessionStore + Session  (disk layout, strict ID boundary, whole-session lock, lazy create)
              └── Ring 1: TurnEngine        (2-verb ReAct kernel: run_turn() -> AsyncIterator[HarnessEvent], cancel())
```

### Layering Invariants
1. **Ring 1 (`TurnEngine`)** only exposes `run_turn(prompt) -> AsyncIterator[HarnessEvent]` and `cancel()`. It reads `(session.config, session.transcript)` before each turn, auto-resets the provider whenever `model` or `transcript` changed, and knows nothing about `fork`, `rewind`, `rename`, REPL, CLI, or ACP.
2. **Ring 2 (`SessionStore` + `Session`)** owns `~/.btr/sessions/<id>`, strict session ID validation + `is_relative_to()` containment, lifecycle-wide `session.lock` (PID + ISO timestamp), atomic persistence of `SessionMeta` and `Config`, and lazy materialization on first prompt. It never imports providers or shells.
3. **Ring 3 (`session_ops`)** composes Ring 2 primitives into `rename`, `set_model`, `rewind`, and `fork`. Every outer frontend (REPL, CLI, benchmarks, future ACP) shares the same functions.
4. **Data boundary:** Zero raw SQL outside `src/btr/memory/`. Zero private `_method` calls across module boundaries.

---

## Configuration vs Machine State

| Artifact | Format | Owner | Notes |
|---|---|---|---|
| `~/.btr/config.toml` | TOML (`tomllib` + flat commented writer) | Human / `btr` | Global defaults; legacy `v0.1` `config.json` is ignored. |
| `<session_dir>/config.toml` | TOML (`tomllib` + flat commented writer) | `Session` | Per-session overrides layered over global config. |
| `<session_dir>/.state/meta.json` | JSON | `Session` | Machine metadata (`SessionMeta`: tokens, counters, status, lineage). |
| `<session_dir>/transcript.json` | JSON | Model / Human / `TranscriptManager` | Untrusted external input; strictly validated on every read. |
| `~/.btr/memory.db` | SQLite WAL + FTS5 (`v3`) | `btr.memory` | Composite `(source, session_id)` raw tables + single schemaless `dreams` / `dreams_fts` table; read-only queries guarded by `set_authorizer()`. |
| `~/.btr/dreams/` | Scratch (`work/<id>/`) + artifacts (`artifacts/<id>/`) | `btr.dream` | OS-sandboxed RW scratch workdirs (retained for inspection) and host-verified copied+hashed artifacts. |

Config bounds semantics:
- `max_turns = 0` (stop immediately) and `tool_output_max_chars = 0` (disable truncation) are valid explicit values.
- `shell_timeout_s < 1` and `provider_timeout_s < 1` fail fast with `ValueError`.

---

## Concurrency, Shells, and Shims

- **Subprocess concurrency:** Providers and shells use `asyncio.create_subprocess_exec`, `asyncio.TaskGroup`, and `asyncio.timeout(provider_timeout_s)` with sequential multi-tool execution per turn.
- **REPL event-loop lifetime:** The interactive REPL runs inside a single `with asyncio.Runner() as runner:` so `input()`/`readline` and `Ctrl+C` stay synchronous on the main thread while `AgyProvider`'s persistent async subprocess stays warm across prompts.
- **Host↔guest path boundary:** `ShellExecutor.map_path()` / `context_paths()` translates host paths (`workdir`, `session_dir`, `transcript.json`, `memory.db`, spillover logs) into shell-visible paths — pass-through locally, container-mapped for `DockerShellExecutor`.
- **Private core tool shims:** Built-in `TOOL.md` docs are packaged under `src/btr/builtin_tools/` and read via `importlib.resources`. On POSIX, `~/.btr/bin/{mem,toolbox}` shims execute `exec "${BTR_PYTHON:-/pinned/python}" -m btr.<module> "$@"` so multiple venvs sharing `~/.btr` never collide and never fall back to an older system Python.
