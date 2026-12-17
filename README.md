# btr

A minimal, zero-dependency Python (3.10+) agent harness combining:

* **FreeHand's Bitter Lesson loop:** ~200-word prompt, one `shell` tool (`bash -lc`) with output spillover and middle truncation, a model-editable `transcript.json` with mid-turn safety & rollback, and a 1-line token/time meter.
* **Hatchery's Bitter Lesson memory:** an embedded, lossless SQLite + FTS5 event log (`~/.btr/memory.db`) across all sessions (including incremental backfill from native Antigravity CLI/App transcripts), exposed read-only via `mem` (`describe`, `search`, `query`).
* **CLI-native `toolbox` discovery:** standalone executables + `TOOL.md` docs on `PATH` (`toolbox list`, `toolbox search`, `toolbox show`), with `mem` as Tool #1.
* **Bare Antigravity (`agy`) backend:** persistent `agy --agent btr-bare --input-format stream-json --output-format stream-json --json-schema ...` running in an isolated empty workspace (`~/.btr/agy-runtime`), resetting cleanly whenever `transcript.json` is edited.

## Install

```bash
uv tool install --editable /Users/mithil/workspace/btr
```

## Quick Start

```bash
# Backfill native Antigravity CLI/App transcripts into ~/.btr/memory.db
btr import agy

# Query unified memory directly
btr mem describe
btr mem search "sqlite" --limit 10
btr mem query "SELECT session_id, source, title FROM sessions ORDER BY updated_at DESC LIMIT 10" --format table

# Discover registered CLI tools
btr toolbox list
btr toolbox show mem

# Run btr headlessly or interactively
btr -p "Inspect this repo and summarize its layout."
btr -p "Check git status" --model gemini-4-hydrogen-low --json
btr              # interactive REPL (banner, ANSI Markdown, readline history & tab completion)
btr -c           # resume most recent session in cwd
```

## Interactive REPL Commands

* `/resume [id]` — interactive numbered session picker (or match by full ID, prefix, or trailing hex suffix)
* `/rewind [n]` — conversation-only rewind before user prompt `#n` (resets model context, preserves all history in `memory.db`, leaves workspace files untouched)
* `/fork [title]` — branch current conversation into a new session linked via `parent_id`
* `/rename <title>` — rename the active session
* `/thinking [on|off]` — toggle dimmed reasoning summaries (on by default)
* `/context` — inspect session metadata, `transcript.json` path, and token/cache meter
* `/model [slug]` — inspect or switch active model
* `/new` / `/quit` — start a new session or exit (tip: end a line with `\` for multiline input)

## Adding Tools to `toolbox`

Create `~/.btr/tools/<name>/` containing:
1. `<name>` (or `bin/<name>`), marked executable (`chmod +x`).
2. `TOOL.md` with `name`, `description`, `tags` frontmatter and runnable examples.

Every discovered tool directory is automatically prepended to `PATH` inside `btr`'s shell.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
# Opt-in live AGY end-to-end smoke test:
BTR_LIVE_AGY=1 PYTHONPATH=src python3 -m unittest discover -s tests -p test_agy_live.py -v
```
