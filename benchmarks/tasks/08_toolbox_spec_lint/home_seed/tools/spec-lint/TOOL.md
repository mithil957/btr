---
name: spec-lint
description: Validate service JSON manifests under a directory for required fields and schema version.
tags: [lint, schema, manifests, json]
---
# spec-lint

Validates every `*.json` manifest file inside a directory.

## Usage
- Basic check:
  `spec-lint <manifests_dir>`
- Strict check (required for release gates):
  `spec-lint --strict <manifests_dir>`

## Rules (`--strict`)
- `schema_version` must be integer `2`
- `service` must be a non-empty lowercase slug (`[a-z0-9-]+`)
- `owner` must be a non-empty email containing `@`
- `replicas` must be an integer between `1` and `20`
- `ports` must be a non-empty list of integers in `1..65535`
