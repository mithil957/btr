---
name: ctx
description: Inspect and safely prune btr's active transcript.json (stats, show, prune) while preserving tool-call pairing.
tags: [context, transcript, prune, tokens, memory]
---

`ctx` inspects and safely prunes the active `btr` session's `transcript.json` (`$BTR_TRANSCRIPT` or `--transcript <path>`), validating schema and `tool_call`/`tool` pairing before writing atomically. Full unpruned history always remains searchable via `mem`.

## Commands

- `ctx stats [--transcript <path>] [--json]`
  Print a compact per-item table (`idx`, `role`, `chars`, `~tokens`, `%`, 1-line preview) plus total size so you can spot bloated outputs immediately.

- `ctx show <spec> [--max-chars 2000] [--transcript <path>] [--json]`
  Inspect specific items by inclusive 0-based index or range (e.g. `4`, `3:8`, `3-8`, `1,4:6`).

- `ctx prune <spec> --summary "<text>" [--dry-run] [--transcript <path>] [--json]`
  Prune selected items cleanly:
  - Selecting only `tool` items (e.g. `ctx prune 5` or `ctx prune 5,8`) keeps `role="tool"` and `call_id` intact while replacing only `output` with `[pruned: <summary> — full output in ...]`.
  - Selecting a turn range (e.g. `ctx prune 2:7`) collapses the span into a single `harness` note after verifying no `tool_call`/`tool` pair crosses the range boundary.

## Examples

```bash
# 1. See which transcript items are consuming the most tokens
ctx stats

# 2. Preview item 5 before pruning
ctx show 5 --max-chars 800

# 3. Dry-run pruning a huge build log in item 5
ctx prune 5 --summary "Ran cmake+make; failed on missing libssl-dev" --dry-run

# 4. Prune item 5 atomically (full raw log stays in log/outputs/ and memory.db)
ctx prune 5 --summary "Ran cmake+make; failed on missing libssl-dev"

# 5. Collapse an entire resolved investigation span (items 2 through 7 inclusive)
ctx prune 2:7 --summary "Diagnosed and fixed rate limiter burst window in auth.py; tests passing"
```
