# btr

A minimal Python (3.13+) agent harness (lean pure-Python core deps: `httpx`, `rich`, `PyYAML`, `prompt-toolkit`) combining:

* **FreeHand's Bitter Lesson loop:** ~200-word prompt, one `shell` tool (`bash -c` on POSIX, `pwsh`/`powershell` on Windows) with output spillover and middle truncation, a model-editable `transcript.json` with mid-turn safety & rollback, and a 1-line token/cache/time meter.
* **Hatchery's Bitter Lesson memory + offline dreaming:** an embedded, lossless SQLite + FTS5 event log (`~/.btr/memory.db`, schema `v3`) across all sessions (including incremental backfill from native Antigravity CLI/App and GitHub Copilot CLI transcripts), plus a single schemaless `dreams` + `dreams_fts` table populated offline by sandboxed `btr dream` runs and queried uniformly read-only via `mem` (`describe`, `search`, `dream`, `session`, `query`).
* **Prefix-cache-preserving Fork, Parallel Fan-Out & Merge:** Git-like branching over warm session context (`btr fork`, `btr fanout`, `btr diff`, `btr merge`, `btr tree`, `btr worktree`, `mem tree`) — keeping parent KV caches warm across forked branches (`ForkBoundary` projection), optional isolated `git worktree` + `--readonly` OS sandboxes, `--race --verify "<cmd>"` verified speculative parallelism, and anchor-based incremental `squash`/`pruned`/`replay` merges.
* **CLI-native `toolbox` discovery:** standalone executables (POSIX scripts + Windows `.cmd` wrappers) and `TOOL.md` docs on `PATH` (`toolbox list`, `toolbox search`, `toolbox show`), with `mem` as Tool #1.
* **Direct HTTP & CLI backends:**
  * **Direct HTTP (`--provider meta|deepseek|mimo|openai|gemini`):** async `httpx` SSE streaming with native `shell` function calling, multimodal `view` attachments, prompt-cache accounting, ETag-cached `models.dev` catalog + `~/.btr/models.json` overrides, and `~/.btr/auth.json` (`0600`) / env-var credentials.
  * **Antigravity (`--provider agy`):** persistent `agy --agent btr-bare --input-format stream-json --output-format stream-json --json-schema ...` in `~/.btr/agy-runtime`.
  * **GitHub Copilot CLI (`--provider copilot`):** isolated `copilot --agent btr-bare --excluded-tools skill sql --disable-builtin-mcps ...` (0 built-in tools) in `~/.btr/copilot-runtime`, with piped `stdin` prompt delivery and `--resume` prompt caching (auto-resetting whenever `transcript.json` is edited).

## Install

### macOS / Linux
```bash
uv tool install --editable /path/to/btr
# or:
pip install -e /path/to/btr
```

### Windows (PowerShell 7+ / Python 3.13+)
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

# Query unified memory directly (searches both dreamed memory and raw history by default)
btr mem describe
btr mem search "sqlite" --limit 10
btr mem dream --cwd
btr mem query "SELECT session_id, source, title FROM sessions ORDER BY updated_at DESC LIMIT 10" --format table

# Offline memory consolidation (sandboxed read-only shell + host-committed `dreams` table)
btr dream                                    # consolidate recent raw history globally
btr dream --scope . -p "Distill repo fixes"  # scoped dream with custom focus prompt
btr dream status                             # show dream counts, watermark, pending raw events
btr dream reset --yes                        # clear `dreams` while preserving raw history

# Branch warm context, race isolated worktrees, diff, merge, and inspect lineage
btr fork "$BTR_SESSION_ID" --readonly --run "Audit parser.py error paths"
btr fanout "$BTR_SESSION_ID" --worktree --race --verify "pytest -q" \
  -p "Try approach A" -p "Try approach B" --git-apply --cleanup-worktree --cleanup-losers
btr diff <branch_id> --patch
btr merge <branch_id> --mode pruned --git-apply --cleanup-worktree
btr tree && btr mem tree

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
* `/fork [title] [--worktree] [--no-cache]` — branch current conversation (shares parent KV cache; optional isolated git worktree)
* `/diff <id>` — inspect post-fork divergence, `squash`/`pruned`/`replay` token budgets, and git worktree patch
* `/merge <id...> [--pruned|--replay] [--git-apply|--git-merge] [--cleanup-worktree]` — fold branch(es) back incrementally without busting parent cache
* `/tree [--all]` — render the session fork/merge lineage DAG
* `/rename <title>` — rename the active session
* `/thinking [on|off]` — toggle dimmed reasoning summaries (on by default)
* `/context` — inspect session metadata, backend/shell, `transcript.json` path, and token/cache meter
* `/model [slug]` — inspect or switch active model
* `/new` / `/quit` — start a new session or exit
* **Multiline input & paste:** bracketed + burst-paste safe (large pastes collapse into an expandable chip), `Shift+Enter` / `Alt+Enter` / `Ctrl+J` / trailing `\` for newlines, `Ctrl+G` / `Ctrl+X Ctrl+E` for `$VISUAL/$EDITOR`, `Ctrl+R` persistent multiline history search, live `/` autocomplete menu, and `Ctrl+C` clear-first ergonomics

## Adding Tools to `toolbox`

Create `~/.btr/tools/<name>/` containing:
1. `<name>` (or `bin/<name>`), marked executable (`chmod +x`) on POSIX, and/or `<name>.cmd` / `<name>.ps1` / `<name>.exe` on Windows.
2. `TOOL.md` with `name`, `description`, `tags` frontmatter and runnable examples.

Every discovered tool directory is automatically prepended to `PATH` inside `btr`'s shell (along with `BTR_PYTHON` pointing to the active Python interpreter).

## Editor Integration (`btr acp` — Zed & Neovim)

`btr acp` exposes a lightweight **Agent Client Protocol (ACP v1)** JSON-RPC 2.0 server over `stdio`, running `btr`'s own autonomous shell tool and exposing `/fork`, `/diff`, `/merge`, `/tree`, `/rewind`, `/rename`, `/model`, `/export`, and `/context` as ACP slash commands.

### Zed (`~/.config/zed/settings.json`)
```json
{
  "agent_servers": {
    "btr": {
      "command": "btr",
      "args": ["acp"]
    }
  }
}
```

### Neovim (`codecompanion.nvim` ACP adapter example)
```lua
require("codecompanion").setup({
  adapters = {
    acp = {
      btr = function()
        return require("codecompanion.adapters").extend("acp", {
          name = "btr",
          formatted_name = "btr",
          commands = {
            default = { "btr", "acp" },
          },
        })
      end,
    },
  },
})
```

## Tests & Static Checks

```bash
# Lint, typecheck, and offline test suite (macOS / Linux / Windows)
uv run ruff check
uv run ty check
uv run pytest -v

# Opt-in live smoke tests:
BTR_LIVE_AGY=1 uv run pytest tests/test_agy_live.py -v
BTR_LIVE_COPILOT=1 uv run pytest tests/test_copilot_live.py -v
```
