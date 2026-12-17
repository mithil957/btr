# btr

A minimal, zero-dependency Python (3.10+) agent harness combining:

* **FreeHand's Bitter Lesson loop:** ~200-word prompt, one `shell` tool (`bash -lc` on POSIX, `pwsh`/`powershell` on Windows) with output spillover and middle truncation, a model-editable `transcript.json` with mid-turn safety & rollback, and a 1-line token/cache/time meter.
* **Hatchery's Bitter Lesson memory:** an embedded, lossless SQLite + FTS5 event log (`~/.btr/memory.db`) across all sessions (including incremental backfill from native Antigravity CLI/App and GitHub Copilot CLI transcripts), exposed read-only via `mem` (`describe`, `search`, `query`).
* **CLI-native `toolbox` discovery:** standalone executables (POSIX scripts + Windows `.cmd` wrappers) and `TOOL.md` docs on `PATH` (`toolbox list`, `toolbox search`, `toolbox show`), with `mem` as Tool #1.
* **Bare CLI backends:**
  * **Antigravity (`--provider agy`):** persistent `agy --agent btr-bare --input-format stream-json --output-format stream-json --json-schema ...` in `~/.btr/agy-runtime`.
  * **GitHub Copilot CLI (`--provider copilot`):** isolated `copilot --agent btr-bare --excluded-tools skill sql --disable-builtin-mcps ...` (0 built-in tools) in `~/.btr/copilot-runtime`, with piped `stdin` prompt delivery and `--resume` prompt caching (auto-resetting whenever `transcript.json` is edited).

## Install

### macOS / Linux
```bash
uv tool install --editable /path/to/btr
# or:
pip install -e /path/to/btr
```

### Windows (PowerShell 7+ / Python 3.10+)
```powershell
git clone https://github.com/mithil957/btr.git
cd btr
python -m pip install -e .
```

## Quick Start

```bash
# Backfill native transcripts into ~/.btr/memory.db
btr import agy
btr import copilot
btr import all

# Query unified memory directly
btr mem describe
btr mem search "sqlite" --limit 10
btr mem query "SELECT session_id, source, title FROM sessions ORDER BY updated_at DESC LIMIT 10" --format table

# Discover registered CLI tools
btr toolbox list
btr toolbox show mem

# Run btr headlessly or interactively (auto-picks agy+bash on POSIX, copilot+pwsh on Windows)
btr -p "Inspect this repo and summarize its layout."
btr --provider copilot --shell pwsh -p "Check git status" --json
btr              # interactive REPL (banner, ANSI Markdown, history & tab completion)
btr -c           # resume most recent session in cwd
```

## Interactive REPL Commands

* `/resume [id]` — interactive numbered session picker (or match by full ID, prefix, or trailing hex suffix)
* `/rewind [n]` — conversation-only rewind before user prompt `#n` (resets model context, preserves all history in `memory.db`, leaves workspace files untouched)
* `/fork [title]` — branch current conversation into a new session linked via `parent_id`
* `/rename <title>` — rename the active session
* `/thinking [on|off]` — toggle dimmed reasoning summaries (on by default)
* `/context` — inspect session metadata, backend/shell, `transcript.json` path, and token/cache meter
* `/model [slug]` — inspect or switch active model
* `/new` / `/quit` — start a new session or exit (tip: end a line with `\` for multiline input)

## Adding Tools to `toolbox`

Create `~/.btr/tools/<name>/` containing:
1. `<name>` (or `bin/<name>`), marked executable (`chmod +x`) on POSIX, and/or `<name>.cmd` / `<name>.ps1` / `<name>.exe` on Windows.
2. `TOOL.md` with `name`, `description`, `tags` frontmatter and runnable examples.

Every discovered tool directory is automatically prepended to `PATH` inside `btr`'s shell (along with `BTR_PYTHON` pointing to the active Python interpreter).

## Tests

```bash
# Offline unit suite (macOS / Linux / Windows)
PYTHONPATH=src python -m unittest discover -s tests -v

# Opt-in live smoke tests:
BTR_LIVE_AGY=1 PYTHONPATH=src python -m unittest discover -s tests -p test_agy_live.py -v
BTR_LIVE_COPILOT=1 PYTHONPATH=src python -m unittest discover -s tests -p test_copilot_live.py -v
```
