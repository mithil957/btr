---
name: toolbox
description: Discover local CLI tools on PATH and inspect their usage and runnable examples.
tags: [discovery, tools, registry]
---

`toolbox` lists, searches, and documents standalone CLI tools registered in `btr`'s built-in `tools/` directory and your personal `~/.btr/tools/` directory.

## Commands

- `toolbox list [--json]`
  Show a concise 1-line summary of every discovered tool.

- `toolbox search "<keywords>" [--json]`
  Search tool names, descriptions, tags, and documentation/examples.

- `toolbox show <name> [--json]` (alias: `toolbox example <name>`)
  Print the full usage guide, examples, and executable path for `<name>`.

## Adding a new tool

Create `~/.btr/tools/<my-tool>/` containing:
1. An executable `<my-tool>` (or `bin/<my-tool>`) with `chmod +x`.
2. A `TOOL.md` file with `name`, `description`, `tags` frontmatter and runnable examples.

`btr` automatically adds every discovered tool's directory to `PATH` inside its shell.

## Examples

```bash
toolbox list
toolbox search sqlite
toolbox show mem
```
