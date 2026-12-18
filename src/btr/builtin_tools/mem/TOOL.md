---
name: mem
description: Read-only SQLite + FTS5 memory tool (describe, search, query) over all past and current sessions.
tags: [memory, sqlite, fts5, search, history]
---

`mem` provides strictly read-only access to `btr`'s unified SQLite event log (`$BTR_MEMORY_DB` or `~/.btr/memory.db`), containing all `btr` sessions plus backfilled Antigravity and Copilot transcripts.

## Commands

- `mem describe [--source <source>] [--json]`
  Inspect SQLite table schemas, total counts, `(source, event_type)` breakdowns, and sampled `payload_json` keys.

- `mem search "<query>" [--source <source>] [--session <id>] [--type <event_type>] [--limit 20] [--json]`
  Run BM25-ranked SQLite FTS5 full-text search across all event content, returning snippets with `session_id` and `seq`.

- `mem query "<SELECT ...>" [--limit 200] [--format json|table]`
  Execute arbitrary read-only SQL queries against `sessions`, `events`, and `events_fts`.

## Examples

```bash
# 1. Inspect database structure and available sources/event types
mem describe

# 2. Full-text search for a past error or decision
mem search "rate limit" --limit 10

# 3. Read a verbatim window of turns around a hit (e.g. seq 20..35)
mem query "SELECT seq, event_type, role, content FROM events WHERE session_id = '<SESSION_ID>' AND seq BETWEEN 20 AND 35 ORDER BY seq" --format table

# 4. List recent sessions
mem query "SELECT session_id, source, title, cwd, updated_at FROM sessions ORDER BY updated_at DESC LIMIT 15" --format table

# 5. Inspect provider-specific JSON fields inside payload_json
mem query "SELECT session_id, seq, json_extract(payload_json, '$.command') AS cmd FROM events WHERE event_type = 'tool_call' ORDER BY id DESC LIMIT 15"
```
