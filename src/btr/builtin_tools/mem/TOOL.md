---
name: mem
description: Read-only SQLite + FTS5 memory tool (describe, search, session, query) over all past and current sessions.
tags: [memory, sqlite, fts5, search, history]
---

`mem` provides strictly read-only access to `btr`'s unified SQLite event log (`$BTR_MEMORY_DB` or `~/.btr/memory.db`), containing all `btr` sessions plus backfilled Antigravity and Copilot transcripts.

## Commands

- `mem describe [--source <source>] [--json] [--pretty]`
  Inspect SQLite table schemas, total counts, `(source, event_type)` breakdowns, and sampled `payload_json` keys.

- `mem search "<query>" [--source <source>] [--session <id>] [--type <event_type>] [--limit 20] [--json] [--pretty]`
  Run BM25-ranked SQLite FTS5 full-text search across all event content, returning snippets with `session_id` and `seq`.

- `mem session <session_id> [--source <src>] [--tail N] [--user-only] [--limit 200] [--max-chars 0] [--json] [--pretty]`
  Read a session's chronological timeline cleanly without hand-writing SQL. Supports exact session IDs or unambiguous prefixes.

- `mem query "<SELECT ...>" [--limit 200] [--format json|jsonl|tsv|table|pretty] [--timeout 10]`
  Execute arbitrary read-only SQL queries against `sessions`, `events`, and `events_fts`. Defaults to compact single-line JSON (`--format json`) to minimize token overhead; use `jsonl` or `tsv` for ultra-compact tables, or `pretty` for indented JSON.

## Examples

```bash
# 1. Inspect database structure and available sources/event types
mem describe

# 2. Full-text search for a past error or decision
mem search "rate limit" --limit 10

# 3. Read the last 20 events of a past session (compact preview)
mem session 20261218-140000 --tail 20 --max-chars 400

# 4. List recent sessions as compact TSV
mem query "SELECT session_id, source, title, updated_at FROM sessions ORDER BY updated_at DESC LIMIT 15" --format tsv

# 5. Inspect provider-specific JSON fields inside payload_json as JSONL
mem query "SELECT session_id, seq, json_extract(payload_json, '$.command') AS cmd FROM events WHERE event_type = 'tool_call' ORDER BY id DESC LIMIT 15" --format jsonl
```
