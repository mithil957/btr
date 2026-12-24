---
name: btr
description: Branch and parallelize your warm session context (fork, fanout, diff, merge, tree, worktree) with shared prompt KV cache.
tags: [fork, merge, branch, fanout, parallel, race, verify, worktree, readonly, tree]
---

Branch your current warm session (`$BTR_SESSION_ID`) without losing prompt KV cache. Child branches inherit your full context up to the fork point while keeping their own transcript (plus optional isolated `git worktree` or `--readonly` OS sandbox).

## Commands

- `btr fork $BTR_SESSION_ID --run "<prompt>" [--worktree] [--readonly] [--verify "<cmd>"] [--git-apply] [--cleanup-worktree] [--max-turns N] [--timeout S] [--json]`
  Fork and run a single child branch headlessly (lock-free; safe from inside a running session). Omit `--run` to create a resumable branch without running it.

- `btr fanout $BTR_SESSION_ID -p "<prompt A>" -p "<prompt B>" [--race] [--verify "<cmd>"] [--worktree] [--readonly] [--git-apply] [--cleanup-worktree] [--cleanup-losers] [--delete-branch] [--concurrency N] [--max-turns N] [--json]`
  Run multiple forked branches in parallel (`--race` cancels slower siblings as soon as the first branch succeeds and passes `--verify "<cmd>"`).

- `btr diff <branch_id> [--patch] [--json]`
  Inspect post-fork divergence, `squash`/`pruned`/`replay` token budgets, and git worktree diff before merging.

- `btr merge <branch_id> [--mode squash|pruned|replay] [--git-apply|--git-merge] [--git-only] [--cleanup-worktree] [--dry-run] [--json]`
  Fold a branch back into its parent (use `--git-only --git-apply` from inside a running parent session to apply only the worktree code changes lock-free).

- `btr tree [session_id] [--all] [--json]` / `btr worktree [list | remove <id> | prune]`
  Inspect the fork/merge lineage DAG or manage isolated git worktrees.

## Examples

```bash
# 1. Parallel speculative race in isolated git worktrees with test verification
btr fanout "$BTR_SESSION_ID" --worktree --race --verify "pytest -q" \
  -p "Try fix approach A" -p "Try fix approach B" \
  --git-apply --cleanup-worktree --cleanup-losers --delete-branch

# 2. Parallel non-git hypothesis exploration (e.g. comparing two algorithms/strategies)
btr fanout "$BTR_SESSION_ID" --race --verify "python3 check.py" \
  -p "Solve using approach A" -p "Solve using approach B"

# 3. Read-only investigative scout (shares parent KV cache; OS-blocked from host writes)
btr fork "$BTR_SESSION_ID" --readonly --run "Audit error paths in parser.py and summarize edge cases"

# 4. Inspect a branch diff and apply only its git changes lock-free
btr diff <branch_id> --patch
btr merge <branch_id> --git-only --git-apply --cleanup-worktree
```
