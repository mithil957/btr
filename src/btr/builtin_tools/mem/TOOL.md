---
name: mem
description: Read-only SQLite + FTS5 memory tool (describe, search, dream, session, query) over raw history and consolidated dreamed memory.
tags: [memory, sqlite, fts5, search, history, dreams]
---

`mem` provides strictly read-only access to `btr`'s unified SQLite database (`$BTR_MEMORY_DB` or `~/.btr/memory.db`), containing:
- **Raw history** (`sessions`, `events`, `events_fts`): lossless append-only transcripts from `btr`, `btr-dream`, Antigravity, and Copilot sessions.
- **Dreamed memory** (`dreams`, `dreams_fts`): offline-consolidated notes, lessons, facts, procedures, graph links (`payload_json.links`), raw provenance (`payload_json.evidence`), and file artifacts created by `btr dream`.

## Commands

- `mem describe [--source <source>] [--json] [--pretty]`
  Inspect SQLite table schemas, total counts, `(source, event_type)` raw breakdowns, `(status, kind)` dreams breakdowns, and sampled `payload_json` keys.

- `mem search "<query>" [--in all|raw|dream] [--source <source>] [--session <id>] [--type <event_type|kind>] [--scope <scope>] [--status active|superseded|archived|all] [--limit 20] [--json] [--pretty]`
  Run FTS5 full-text search across **both dreamed memory and raw events by default** (`--in all`, using Reciprocal Rank Fusion so neither layer starves the other). Hits are clearly tagged `[dream:<kind>]` or `[raw:<source>]`. Passing `--source` or `--session` with default `--in all` automatically narrows to `raw`.

- `mem dream [id] [--scope <scope|.>] [--cwd] [--kind <kind>] [--status active|superseded|archived|all] [--include-runs] [--limit 50] [--json] [--pretty]`
  Without an ID, list consolidated dreams (use `--cwd` for current workdir + global). With an exact ID or unambiguous prefix, inspect the full dream including content, outbound/inbound links, raw evidence citations, and artifact path/hash.

- `mem session <session_id> [--source <src>] [--tail N] [--user-only] [--limit 200] [--max-chars 0] [--json] [--pretty]`
  Read a session's chronological timeline cleanly without hand-writing SQL. Supports exact session IDs or unambiguous prefixes.

- `mem tree [session_id] [--all] [--limit 200] [--json] [--pretty]`
  Show the fork/merge session lineage DAG read-only (auto-focuses `$BTR_SESSION_ID`; supports exact IDs or unambiguous prefixes/suffixes).

- `mem query "<SELECT ...>" [--limit 200] [--format json|jsonl|tsv|table|pretty] [--timeout 10]`
  Execute arbitrary read-only SQL queries (including `WITH RECURSIVE` graph traversals and `json_each` / `json_extract`) against `dreams`, `dreams_fts`, `sessions`, `events`, and `events_fts`. Defaults to compact single-line JSON (`--format json`); use `jsonl` or `tsv` for ultra-compact tables, or `pretty` for indented JSON.

## Examples

```bash
# 1. Inspect database structure, raw event types, and dreamed memory breakdown
mem describe

# 2. Unified search across dreamed memory + raw history (default: --in all)
mem search "rate limit" --limit 10

# 3. Search only consolidated dreams or inspect active dreams for this workdir
mem search "sqlite wal" --in dream --limit 10
mem dream --cwd
mem dream <dream-row-id>

# 4. Read the last 20 events of a past session (compact preview)
mem session 20261218-140000 --tail 20 --max-chars 400

# 5. Multi-hop graph traversal over dream links via WITH RECURSIVE + json_each
mem query "WITH RECURSIVE walk(id, depth) AS (
  SELECT 'root-note', 0
  UNION
  SELECT json_extract(j.value, '$.to'), w.depth + 1
  FROM walk w
  JOIN dreams d ON d.id = w.id
  JOIN json_each(d.payload_json, '$.links') j
  WHERE w.depth < 3
)
SELECT w.depth, d.id, d.kind, d.title FROM walk w JOIN dreams d ON d.id = w.id" --format tsv

# 6. Join dream evidence citations back to raw sessions/events for provenance verification
mem query "SELECT d.id, d.title, s.source, s.session_id, s.title AS session_title
FROM dreams d, json_each(d.payload_json, '$.evidence') ev
JOIN sessions s ON s.source = json_extract(ev.value, '$.source')
               AND s.session_id = json_extract(ev.value, '$.session_id')
WHERE d.status = 'active'" --format jsonl
```
