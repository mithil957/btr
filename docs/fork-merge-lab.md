# `btr` Fork & Merge Experimental Lab (`exp/fork-merge`)

> Experimental branch exploring Git-grade **Fork + Merge** workflows for minimal Bitter-Lesson coding agents.
> Baseline: `btr v0.4.0` (`8c8e89a`, 171 tests passing).

---

## 1. Forensic Audit of Baseline (`v0.4.0`) Fork & Merge

Reading `session_ops.py`, `session.py`, `transcript.py`, `engine.py`, `commands.py`, `providers/{gemini,openai_compat,agy}.py`, and `memory/{store,reader}.py` uncovered **5 concrete bugs & structural gaps**:

1. **Bug 1 — Index-only fork slicing silently drops post-fork items when a branch prunes/deletes earlier items (`session_ops.py:185-192`).**
   - `_resolve_fork_point()` checks `lcp = _common_prefix_len(target, branch)` and falls back to `branch.meta.fork_item_index` whenever `lcp == 0`.
   - If a branch deletes items `0..2` before its fork point (e.g. via transcript editing), `lcp == 0` triggers the fallback to the stale integer `fork_item_index`, silently dropping post-fork turns!
   - Grandchild merges (`S0 -> B1 -> B2`, merge `B2` into `S0`) fail completely if either endpoint edited item `0`.
   - **Fix:** Anchor-based fork-point resolution (`SessionMeta.fork_anchor_ids`) + target item-ID membership LCA matching.

2. **Bug 2 — No incremental merge cursor (duplicate merges & API-breaking duplicate `call_id`s).**
   - Calling `merge(target, branch)` twice duplicates the entire divergence slice (and in `replay` mode injects duplicate `tool_call` IDs into `target`, breaking strict OpenAI/Gemini APIs).
   - Continuing work on a branch after a first merge and merging again re-merges already-folded history instead of only new turns.
   - **Fix:** Per-target `MergeCursor` bookmarks in `SessionMeta.merged_branches` supporting incremental re-merge, up-to-date detection, rewind fallback, and explicit `force=True` with safe ID remapping.

3. **Bug 3 — Incomplete replay pairing validation (`session_ops.py:210-237`).**
   - `_validate_replay_pairing()` allows a divergence `ToolResultItem` referencing an already-answered pre-fork `call_id` from `target` (creating an orphan tool result!).
   - Does not reject duplicate `ToolResultItem`s for the same `call_id`, out-of-order `ToolResultItem` before its `AssistantItem`, or `call_id` collisions with `target`.
   - Replays noisy branch `[btr] turn N | context ...` harness meter lines into `target`.
   - **Fix:** Strict chronological 1:1 pairing validation inside `divergence`, collision-safe `item.id`/`call_id` remapping, and optional meter stripping (`strip_meters=True`).

4. **Bug 4 — Both `/fork` and `/merge` unnecessarily bust prompt KV-caches!**
   - **On `/fork`:** `format_session_header()` puts `session_id` and `transcript_path` at the very top of `systemInstruction` / `messages[0]` / byte 0 of `agy`, and `openai_compat.py` sets `prompt_cache_key = session_id`. Every fork immediately invalidates 100% of the shared prompt prefix cache (potentially 50k–200k tokens!).
   - **On `/merge`:** `merge()` calls `target.replace_transcript(...)`, bumping `transcript.version += 1`. `TurnEngine._sync_before_turn()` sees the version bump, kills warm `AgyProvider` subprocesses (`await provider.close()`), sets `reset=True`, and clears `GeminiHttpProvider._thought_signatures` — even though merge is strictly **append-only**!
   - **Fix:**
     - **Append-only merge:** `TranscriptManager.append_items()` + `Session.append_transcript()` + prefix-digest verification in `TurnEngine._sync_before_turn()` (zero subprocess restart, warm delta streaming on `AgyProvider`, preserved `_thought_signatures` on `Gemini`).
     - **Prefix-Cache-Preserving Fork ("Zero-Cost Fork"):** Preserve `cache_origin_session_id` & `cache_origin_workdir` in the prefix header + `prompt_cache_key`, and project a virtual fork-boundary `HarnessNote` announcing the new `session_id` / `transcript_path` / `workdir` at `items[fork_idx]` in `TurnEngine._items_for_provider()` without polluting `transcript.json` or future merge slices!

5. **Gap 5 — Missing Git-like inspection, intermediate merge modes, headless fan-out, and code+context isolation.**
   - Only binary `squash` vs `replay` (missing **`pruned`** replay, **cherry-pick** `--items`, **`--dry-run`**, **`diff_branch`**, **multi-branch fan-in**, and **DAG `/tree`**).
   - No CLI subcommands (`btr fork`, `btr merge`, `btr diff`, `btr tree`) or headless parallel fork-and-run (`--run` / fan-out with `BTR_DEPTH` guard and optional read-only OS sandbox).
   - Session forks share the same working tree on disk — parallel coding branches can clobber each other without optional **`git worktree` coupling**.

---

## 2. Experimental Pillars & Wave Plan

| Wave | Pillar | Goal | Status |
|---|---|---|---|
| **Wave 1** | Pillar 1 | Anchor-based fork/merge engine, `MergeCursor` incremental merge, strict replay validation + ID remap, `pruned` & cherry-pick & `dry_run` & `diff_branch` & `merge_many`, append-only cache-preserving merge | Done |
| **Wave 2** | Pillar 2 | Prefix-Cache-Preserving Fork ("Zero-Cost Fork") across `Gemini`, `OpenAI-compat`, `Agy` + byte-identical prefix proofs & token-savings benchmark | Done |
| **Wave 3** | Pillar 3a | `memory.db` DAG queries, `/tree`, `/diff`, upgraded `/merge` & `/context` (REPL + ACP), CLI `btr fork/merge/diff/tree` | Done |
| **Wave 4** | Pillar 3b | Headless Fork-and-Run & Parallel Fan-Out/Fan-In (`BTR_DEPTH` guard, optional OS read-only sandbox via `dream_shell`, speculative `--race` cancellation) | Done |
| **Wave 5** | Pillar 4 | Coupled Code + Context Forking (`git worktree` + prefix-cache-preserving session fork + unified context/git diff & cleanup) | Done |
| **Wave 6** | Hardening | Adversarial bug fixes (`--readonly` provider tool-schema cache pin, true read-only `SessionStore`), `mem tree`, `--verify` verified speculative race, 250-step DAG fuzzer | Done |
| **Wave 7** | Benchmarks & Triage | Lock-free `--git-only` / standalone `--git-apply`, real-subprocess wire-HTTP E2E suite, quantitative benchmark suite, Bitter-Lesson `v0.5` triage | Done |
| **Wave 8** | Final | Full `ruff` + `ty` + `pytest` verification and final synthesis report | Done |

---

## 3. Experiment Log

### Wave 1 — Bulletproof Anchor-Based Fork/Merge Engine & Append-Only Warm Merge
- **Changes:**
  - `src/btr/types.py`: Added `MergeCursor` dataclass and backward-compatible `SessionMeta` fields (`fork_anchor_ids`, `cache_origin_session_id`, `cache_origin_workdir`, `merged_branches`).
  - `src/btr/transcript.py` & `src/btr/session.py`: Added `TranscriptManager.prefix_digest()`, `TranscriptManager.append_items()`, and `Session.append_transcript()` (append-only, leaves `transcript.version` untouched).
  - `src/btr/engine.py`: Upgraded `TurnEngine._sync_before_turn()` to verify prefix stability (`version`, `synced_len`, `prefix_digest`) so append-only merges keep warm providers (`AgyProvider`) alive and stream delta-only without clearing `GeminiHttpProvider._thought_signatures`.
  - `src/btr/session_ops.py`:
    - Anchor-based `_resolve_fork_point()` resilient to branch prefix deletions, target pruning, rewinds, sibling merges, and multi-hop grandchild LCA merges.
    - Incremental `MergeCursor` tracking (blocks duplicate merges, slices only newly added branch turns on subsequent merges, recovers cleanly after branch rewinds, supports explicit `force=True` with collision-safe `item.id`/`call_id` remapping).
    - Strict chronological 1:1 tool-call pairing validation (rejects pre-fork orphan tool results, duplicate tool results, and out-of-order results) + automatic `[btr] turn N | context ...` meter stripping (`strip_meters=True`).
    - Added **`mode="pruned"`** (keeps reasoning & tool calls verbatim while compacting bulky `ToolResultItem`s into memory/path pointers), **cherry-pick `items_spec`** (with automatic tool-call/result pair closure), **`dry_run=True`**, **`diff_branch()`**, and **`merge_many()`** (fan-in comparative synthesis).
- **Verification:** `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest -q` -> **179 passed, 8 skipped** (8 new Wave 1 tests in `tests/test_fork_merge_lab.py`).


### Wave 2 — Prefix-Cache-Preserving Fork ("Zero-Cost Fork")
- **Design:**
  - `src/btr/types.py`: Added `ForkBoundary(item_index, parent_id, session_id, workdir)` and `SessionMeta.fork_boundaries`.
  - `src/btr/session_ops.py`: `fork(..., preserve_cache=True)` inherits `cache_origin_session_id`, `cache_origin_workdir`, and ancestor `fork_boundaries`, appending a boundary at `fork_item_index`; `rewind()` prunes invalidated boundaries.
  - `src/btr/engine.py`:
    - `format_session_header()` pins the top `[SESSION CONTEXT]` header (and `active_dream_counts(workdir=...)` and OpenAI/DeepSeek `prompt_cache_key`) to `cache_origin_session_id` while the inherited prefix remains intact.
    - `project_provider_items()` virtually injects compact `[btr] forked from session ...` boundary `HarnessNote`s at the exact fork index(es) — keeping `transcript.json` clean on disk and preventing fork metadata from leaking into future `merge()` slices.
    - Updated `TurnEngine` `provider.mark_synced(len(self._items_for_provider()))` so delta sync stays exact across virtual boundary items.
    - Graceful fallback: if the forked session deletes/replaces item 0 (invalidating the inherited cache), `format_session_header()` automatically reverts to the child's own header.
- **Empirical Simulation Results (8-file ~10k-token parent + noisy debug branch):**
  - **Shared prefix overlap on Turn 1 of Fork:**
    - `preserve_cache=True` (Zero-Cost Fork): **100.0%** on OpenAI (`40,988/40,989 B` + shared `prompt_cache_key`), **100.0%** on Agy (`35,440/35,440 B`), **100.0%** on Gemini (`systemInstruction`, `tools`, and `contents[:N]` identical). Grandchild `S0 -> B1 -> B2` matches **both** `S0` and `B1` byte-for-byte.
    - `preserve_cache=False` (v0.4 baseline): **4.4%** on OpenAI (`1,788/40,989 B` + different `prompt_cache_key`), **0.1%** on Agy (`46/35,440 B`), **0%** on Gemini (`systemInstruction` differs on line 2).
  - **Merge mode token budgets (4-item noisy branch):**
    - `squash`: `~85 tok` (**98.7%** saved vs replay)
    - `pruned`: `~302 tok` (**95.2%** saved vs replay — retains full reasoning & tool calls)
    - `replay`: `~6,343 tok`
- **Verification:** `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest -q` -> **182 passed, 8 skipped** (11 tests in `tests/test_fork_merge_lab.py`).


### Wave 3 — DAG Lineage `/tree`, Pre-Merge `/diff`, Unified Slash Commands, & CLI Subcommands (`btr fork|diff|merge|tree`)
- **Changes:**
  - `src/btr/memory/lineage.py`: Added cycle-safe `build_session_tree()` (walks upward to lineage root and BFS downward to collect ancestors/siblings/children/grandchildren + reverse `merged_into` edges from `meta_json`) and `format_session_tree()` ASCII DAG renderer with `[fork@N, cache, wt:branch]` and `✓ merged (mode)` / `(unmerged)` badges. Wired into both `MemoryStore.session_tree()` and read-only `MemoryReader.session_tree()`.
  - `src/btr/session.py`:
    - Synced `merged_branches` summary and `turn` into `memory.db` `sessions.meta_json` on `sync_memory_session()` (and on every `_upsert_merge_cursor()`), so `btr tree` and `/tree` reflect live merge edges immediately without scanning session directories.
    - Added non-locking `SessionStore.open_readonly()` with `readonly=True` write-guard on `Session` mutators — enabling lock-free `btr diff` and **live agent self-forking** (`btr fork $BTR_SESSION_ID`) without `SessionBusy`!
  - `src/btr/session_ops.py`:
    - `fork()` now supports optional `workdir` override (preserving `cache_origin_workdir` for Zero-Cost Fork) AND repairs open in-flight tool calls **only in the child copy** when snapshotting a live parent mid-tool-call, keeping items `0..N-1` byte-identical for KV-cache reuse while preventing synthetic closing `ToolResultItem`s from leaking back into parent/sibling merges.
    - `merge_many()` now accepts optional top-level `summary` header.
  - `src/btr/commands.py`, `src/btr/runtime.py`, `src/btr/acp.py`:
    - Added `/diff <branch_id> [--force]` (with squash/pruned/replay token budgets & cherry-pick indices) and `/tree [--all] [--limit N]` to `SHARED_SLASH_COMMANDS` across both REPL and ACP.
    - Upgraded `/merge` to expose `--mode squash|pruned|replay`, `--pruned`, `--replay`, `--items SPEC`, `--force`, `--dry-run`, and multi-branch fan-in (`/merge b1 b2 ...`).
    - Upgraded `/fork` with `--no-cache` and `/context` with `cache_root:` and `merged:` telemetry.
  - `src/btr/branch_cli.py` & `src/btr/cli.py`: Added first-class `btr fork`, `btr diff`, `btr merge`, and `btr tree` CLI subcommands (all with `--json` output for scripting and agent self-composition).
- **Verification:** `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest -q` -> **185 passed, 8 skipped** (14 tests in `tests/test_fork_merge_lab.py`).


### Wave 4 — Headless Fork-and-Run, OS Read-Only Sandbox, Recursion Guard, & Speculative Parallel Fan-Out
- **Design & Key Discovery:**
  - **Cache-preserving `--readonly` forks (`cache_origin_shell` pinning):** A subtle cache-bust hazard surfaced during Wave 4 design: changing `shell_name` from `bash -c` to `readonly-seatbelt bash -c` on a forked scout would alter line 4 of `[SESSION CONTEXT]` and invalidate 100% of the ancestor KV prefix cache! Pinning `SessionMeta.cache_origin_shell` in `format_session_header()` while announcing `shell:` + `sandbox: read-only` inside the projected virtual `ForkBoundary` note achieves **both** 100% byte-identical prompt prefix sharing **and** full agent self-awareness of the read-only sandbox.
  - **Concurrency-safe per-runtime env propagation:** `TurnEngine` and `SessionRuntime` now accept per-instance `extra_env` (never mutating process-global `os.environ`), injecting `BTR_DEPTH`, `BTR_MAX_DEPTH`, and `BTR_PARENT_SESSION_ID` cleanly across concurrent `asyncio.gather` branches.
- **Changes:**
  - `src/btr/readonly_shell.py`: New fail-closed `ReadOnlyShellExecutor` reusing `dream_shell.py` OS sandbox primitives (`seatbelt` on macOS, `bwrap` on Linux). Denies writes everywhere outside `<session_dir>` and `<session_dir>/.ro_scratch`, blocks credential paths (`~/.ssh`, `~/.aws`, `~/.btr/auth.json`), scrubs secret env vars, and blocks outbound network by default (`--allow-network` optional).
  - `src/btr/fanout.py`:
    - `check_fork_depth()` + `RecursionDepthError` enforcing `BTR_DEPTH < BTR_MAX_DEPTH` (default `3`) before spawning any child branch.
    - `run_fork_headless()` for lock-free self-forking (`store.open_readonly(parent_id)` -> `session_ops.fork()` -> `SessionRuntime.from_session()`) with per-branch overrides (`model`, `provider`, `reasoning_effort`, `max_turns`, `readonly`, `timeout_s`).
    - `fanout_forks()` supporting bounded concurrency (`asyncio.Semaphore`), partial failure isolation, **`strategy="all"`** (parallel map-reduce), and **`strategy="race"`** (speculative race: immediately cancels slower siblings on first `status="done"` result, deterministically awaits `runtime.aclose()` to release locks & kill subprocess trees, while ignoring fast failures so other branches can still win!), plus optional `auto_merge_branches()` (`squash` / `pruned` / `replay`, gracefully skipping if parent is locked by an active agent).
  - `src/btr/branch_cli.py` & `src/btr/cli.py`:
    - Upgraded `btr fork` with `--run/-p`, `--readonly`, `--sandbox`, `--allow-network`, `--provider`, `--model`, `--reasoning-effort`, `--max-turns`, `--timeout`, `--max-depth`, `--merge [squash|pruned|replay]`, `--merge-summary`, and `--json`.
    - Added `btr fanout` subcommand (`-p` repeatable, `--prompts-file` JSON/text, `--models m1,m2`, `--titles`, `--concurrency`, `--race`, `--readonly`, `--merge`, `--json`).
    - Upgraded `btr merge` to open branch sessions via `store.open_readonly()` so merging never contends on branch locks.
- **Verification:** `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest -q` -> **190 passed, 8 skipped** (19 tests in `tests/test_fork_merge_lab.py`, including live macOS Seatbelt OS read-only enforcement, byte-identical `--readonly` cache prefix verification, `BTR_DEPTH` guard, busy-parent graceful merge skip, and speculative `--race` sibling cancellation & lock cleanup).


### Wave 5 — Coupled Code + Context Forking (`git worktree` + Zero-Cost Prefix Cache + Unified Diff/Apply/Merge/Cleanup)
- **Design & Key Discoveries:**
  - **100% KV-cache preservation across isolated git worktrees:** Pinning `cache_origin_workdir` in `[SESSION CONTEXT]` while projecting `workdir:` + `git_worktree: branch <name> root <path> (isolated git worktree)` in the virtual `ForkBoundary` note gives each coding branch its own filesystem checkout & git branch with **zero prompt cache invalidation** (including nested grandchild worktrees `S0 -> wt1 -> wt2`!).
  - **Non-mutating complete git snapshots via temporary `GIT_INDEX_FILE`:** Both `inspect_git_branch()` / `generate_git_patch()` and `--copy-dirty` copy `<worktree_git_dir>/index` into a temp directory and run `git add -A && git diff --cached --binary <base>` against the temp index — capturing committed, staged, unstaged, AND untracked non-ignored files without ever touching the real worktree index!
  - **Concurrency-safe parallel worktree creation:** `create_git_worktree()` and `remove_git_worktree()` coordinate via `fcntl.flock` on `<home>/worktrees/.lock`, eliminating git ref-lock races during parallel `btr fanout --worktree`.
  - **Atomic code+context merge semantics:** `session_ops.merge(..., git_action="apply"|"merge")` validates/executes git integration *before* mutating the target transcript; on conflict, `git merge --abort` (or `git apply --check` rejection) raises `GitConflictError`, leaving both the target repo working tree and target transcript 100% clean.
  - **Relative subdirectory preservation & nested root tracking:** If the parent session is inside a monorepo subdir (`packages/app`), the worktree fork automatically sets `child.workdir = <wt>/packages/app` and records the true main repo root via `git worktree list --porcelain` (even when forking from inside another worktree).
- **Changes:**
  - `src/btr/worktree.py`: New stdlib-only git worktree module (`create_git_worktree`, `inspect_git_branch`, `generate_git_patch`, `apply_worktree_patch`, `merge_worktree_branch`, `remove_git_worktree`, `NotAGitRepoError`, `GitConflictError`).
  - `src/btr/types.py`, `src/btr/session.py`, `src/btr/engine.py`: Added optional backward-compatible `worktree_path`, `worktree_repo_root`, `git_branch`, `git_base_commit` metadata, synced to `memory.db` (automatically lighting up `[fork@N, cache, wt:<branch>]` in `/tree` and `btr tree`), and projected `git_worktree:` in `ForkBoundary` / non-cache-pinned headers.
  - `src/btr/session_ops.py`, `src/btr/runtime.py`, `src/btr/fanout.py`: Added `worktree`, `worktree_branch`, `worktree_path`, `copy_dirty` to `fork()` / `spawn_fork()` / `ForkRunSpec`, unified `BranchDiff.git_diff`, `merge(..., git_action, cleanup_worktree, force_cleanup, delete_branch)`, and git summaries in squash/fan-in notes & `ForkRunResult`.
  - `src/btr/commands.py`, `src/btr/branch_cli.py`, `src/btr/cli.py`: Added `--worktree`/`-w`, `--worktree-branch`, `--copy-dirty` to `/fork`, `btr fork`, `btr fanout`; unified `Git worktree:` display + `btr diff --patch`; `--git-apply`/`--git-merge`/`--cleanup-worktree`/`--delete-branch` on `/merge` and `btr merge`; and new `btr worktree [list | remove | prune]` lifecycle CLI.
- **Verification:** `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest -q` -> **193 passed, 8 skipped** (22 tests in `tests/test_fork_merge_lab.py`).


### Wave 6 — Adversarial Hardening, `mem tree`, Verified Speculative Race (`--verify`), & 250-Step DAG Fuzzer
- **Real Bugs Caught via Adversarial Audit & Testing:**
  1. **`--readonly` fork KV-cache leak via `provider.shell_name`:** Even though Wave 4 pinned `shell: bash -c` in `[SESSION CONTEXT]`, `SessionRuntime.from_session()` still passed `ReadOnlyShellExecutor.shell_name` (`readonly-seatbelt bash -c`) into `create_provider()`, changing both the system prompt and the `shell` tool declaration before `messages[0]` and busting 100% of KV prefix cache!
     - **Fix:** Added `provider_shell_name_for_session()` in `src/btr/engine.py` and wired it into `SessionRuntime._build_provider()` / `from_session()` so cache-preserving forks pin provider prompts & tool schemas to `cache_origin_shell` while `session.meta.shell` and the virtual `ForkBoundary` note advertise the real active sandboxed shell. Verified byte-for-byte end-to-end across OpenAI & Gemini request payloads built via `SessionRuntime.from_session()`.
  2. **Read-only sandbox SQLite write crash in `SessionStore.open_readonly()` & CLI read commands:** `open_readonly()` opened a writable `MemoryStore(db_path)` (which runs `PRAGMA journal_mode=WAL` / `CREATE TABLE`), and `cmd_diff`/`cmd_tree`/`cmd_worktree list` called `ensure_home()` — failing inside OS read-only sandboxes!
     - **Fix:** Added `SessionStore(..., readonly=True)` (uses `btr_home()` without creating dirs/files, blocks `create()`/`open()`), made `open_readonly()` strictly read-only (`store=self._shared_store`, falling back to `MemoryReader` for `memory_stats()`, `active_dream_counts()`, `related_sessions()`, `session_tree()`), and wired read-only mode into `btr diff`, `btr tree`, and `btr worktree list`. Verified live by running `mem tree`, `btr tree`, `btr diff`, and `btr worktree list` as real subprocesses inside macOS Seatbelt `ReadOnlyShellExecutor` (all exit `0`).
  3. **Cancelled-sibling worktree leak in `fanout_forks(strategy="race", cleanup_losers=True)`:** Synthesized `ForkRunResult` objects for cancelled slow siblings omitted `worktree_path`/`git_branch`, causing `cleanup_losers` to miss them.
     - **Fix:** Track `branch_wts` on `on_runtime_created` and populate `worktree_path`/`git_branch` on cancelled/error `ForkRunResult`s — verified zero leaked worktrees via `git worktree list --porcelain`.
- **New Bitter-Lesson Primitives & Verification:**
  - **`mem tree [session_id]` (`src/btr/memory/cli.py`, `src/btr/memory/reader.py`):** Read-only lineage DAG inspection with prefix/suffix resolution (`MemoryReader.resolve_session_id()`) and `$BTR_SESSION_ID` auto-focusing — works even inside `--readonly` sandboxes.
  - **Verified Speculative Fan-Out (`--verify "<cmd>"`, `--git-apply`/`--git-merge`, `--cleanup-losers` in `fanout.py` & `branch_cli.py`):** Runs any shell command (e.g. `pytest`) in each branch's isolated workdir/worktree after the agent finishes. In `--race` mode, fast broken branches (`status="verify_failed"`) never win or cancel siblings; the first branch to pass `--verify` wins, cancels slower siblings, atomically applies/merges both code + context, and cleans up all loser worktrees — zero hardcoded judge LLM!
  - **Property-Based Randomized DAG Fuzzer (`TestWave6HardeningVerifyAndFuzzer`):** 5 seeds × 50 random operations = **250 randomized DAG transitions** (turns, tool turns, cache/fresh forks, prefix pruning, rewinds, squash/pruned/replay merges, incremental re-merges, sibling/ancestor merges) checking 6 strict structural invariants after every single step with 0 violations.
- **Verification:** `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest -q` -> **197 passed, 8 skipped** (26 tests in `tests/test_fork_merge_lab.py`).

### Wave 7 — Live Self-Fork Git Integration, Real-Subprocess Wire-HTTP E2E, Quantitative Benchmarks, & `v0.5` Triage
- **Lock-Free Git Integration for Live Self-Forking Agents (`src/btr/fanout.py`, `src/btr/branch_cli.py`, `src/btr/memory/cli.py`):**
  - **Problem Caught:** When a running `btr` agent (holding `session.lock` on `$BTR_SESSION_ID`) ran `btr fanout $BTR_SESSION_ID -w --race --verify "..." --git-apply`, `branch_cli.py` previously required `--merge` (which attempted to lock `$BTR_SESSION_ID`, failed with `SessionBusy`, and aborted git integration even though the agent already receives the winning branch summary in its `ToolResultItem`!).
  - **Fix:** Added `StandaloneGitIntegration` + `integrate_branch_git_only()` (opens both parent and branch via `store.open_readonly()` with zero lock contention), unlocked standalone `--git-apply`/`--git-merge`/`--cleanup-worktree` on `btr fanout` and `btr fork --run` without requiring `--merge`, added `btr merge <branch> --git-only --git-apply`, tracked worktree metadata on errored branches for `--cleanup-losers`, and added `if __name__ == "__main__"` to `src/btr/memory/cli.py`.
- **Real-Subprocess Wire-Level HTTP E2E Suite (`tests/test_fork_merge_e2e.py`):**
  - Built a deterministic stdlib `ThreadingHTTPServer` OpenAI Chat Completions SSE mock server and drove **real `python -m btr` OS child processes** end-to-end:
    1. Live parent agent runs `btr fanout $BTR_SESSION_ID -w --race --verify "python -m unittest -q" -p A -p B -p C --git-apply --cleanup-worktree --cleanup-losers --delete-branch` mid-tool-call while holding `session.lock`. Broken Branch A fails `--verify`, correct Branch B wins, slow Branch C is cancelled, Branch B's patch applies lock-free to the parent repo, parent tests pass, and zero worktrees or `btr/*` branches leak. Wire capture confirms **100% byte-identical `X-Session-ID`, `prompt_cache_key`, `tools`, `messages[0]`, and `messages[:k]`** across parent and children plus real OS `BTR_DEPTH=1` / `BTR_PARENT_SESSION_ID` propagation.
    2. Live parent agent runs `btr fork $BTR_SESSION_ID --readonly --run ...` under macOS Seatbelt; wire capture proves **100% byte-identical `tools` schema, `system` prompt, cache keys, and message prefix** while Seatbelt blocks host file writes and allows repo reads.
    3. Real CLI subprocess round-trip across `btr fork -w`, `btr diff --patch`, `btr merge --git-only --git-apply` (while parent holds `session.lock`), `btr tree`, `mem tree`, and `btr worktree list`.
- **Quantitative Benchmark Suite (`benchmarks/fork_merge_bench.py` — reproducible, zero API cost):**
  - **KV Prefix Cache & Projected Fan-Out Input Cost (causal prefix order: `system -> tools -> messages`):**
    | Context | Variant | OpenAI LCP% | Key Match | Gemini LCP% | Agy LCP% | OpenAI N=8 | Gemini N=8 |
    |---:|---|---:|:---:|---:|---:|---:|---:|
    | 5,000 tok | `cache_plain` / `worktree` / `readonly` | **100.0%** | yes | **100.0%** | **100.0%** | **$0.0112** | **$0.0090** |
    | 5,000 tok | `no_cache_baseline` | 8.6% | NO | 6.9% | 0.2% | $0.1012 | $0.0760 |
    | 20,000 tok | `cache_plain` / `worktree` / `readonly` | **100.0%** | yes | **100.0%** | **100.0%** | **$0.0412** | **$0.0330** |
    | 20,000 tok | `no_cache_baseline` | 2.4% | NO | 1.9% | 0.1% | $0.4012 | $0.3154 |
    | 100,000 tok | `cache_plain` / `worktree` / `readonly` | **100.0%** | yes | **100.0%** | **100.0%** | **$0.2012** | **$0.1610** |
    | 100,000 tok | `no_cache_baseline` | 0.5% | NO | 0.4% | 0.0% | $2.0012 | $1.5953 |
  - **Merge Mode Context Bloat (Noisy Debugging Branches):**
    - 1 branch: `squash` **67 tok** (**97.9%** saved), `pruned` **450 tok** (**86.2%** saved, preserves full reasoning + tool calls), `cherry-pick` **54 tok**, `replay` **3,259 tok**.
    - 8 branches: `squash` **350 tok** (**98.7%** saved), `pruned` **3,600 tok** (**86.2%** saved), `replay` **26,072 tok**.
  - **Warm Append-Only Merge (20k-token parent -> Turn T+1):** `version` unchanged, `prefix_digest` stable, `prompt_cache_key` stable, **100.00%** wire shared prefix (`94,844 / 94,846 B`), **99.7%** stateful delta savings (`~65 tok` vs `~23,773 tok` full reset).
  - **Fork & Git Worktree Latency (median / p95 on Apple Silicon):**
    | Repo Size | Session Fork | Worktree Fork (1x) | Parallel 4x Worktrees (Total) | `diff_branch` (Temp Index) | `merge --git-apply --cleanup` |
    |---:|---:|---:|---:|---:|---:|
    | 50 files | 5.3 / 5.6 ms | 141.8 / 145.8 ms | 324.8 ms | 176.4 / 182.1 ms | 564.0 / 578.6 ms |
    | 250 files | 5.5 / 5.9 ms | 174.6 / 185.3 ms | 438.5 ms | 229.8 / 233.2 ms | 643.6 / 722.0 ms |
    | 1,000 files | 5.1 / 5.8 ms | 278.6 / 322.4 ms | 1,052.5 ms | 287.3 / 403.1 ms | 692.1 / 934.9 ms |

---

## 4. Bitter-Lesson `v0.5` Keep-vs-Cut Triage

This experimental branch (`exp/fork-merge`) intentionally explored the full fork/merge design space (`~9.5k` LOC incl. tests & benchmarks). Before graduating features to `main` (`v0.5`), apply `btr`'s *"minimal loop; nothing else is decided for you"* filter:

| Tier | Capabilities | Recommendation for `v0.5` |
|---|---|---|
| **Tier 1 — Ship Core (Must-Keep)** | Anchor-based fork/merge + `MergeCursor`, strict tool-call pairing + ID remap, warm append-only merge (`prefix_digest`), `pruned` merge mode, `ForkBoundary` Zero-Cost KV-cache projection + `provider_shell_name_for_session()`, `SessionStore(..., readonly=True)` / `open_readonly()`, `memory/lineage.py` + `mem tree` + `/tree` + `/diff` | **Graduate verbatim.** Fixes real v0.4 data-corruption/cache bugs, yields ~10× cheaper branching, and adds zero policy lock-in. |
| **Tier 2 — Ship Composable CLI Primitives** | `btr fork --run` + `--worktree` + `--readonly` + `BTR_DEPTH` guard; `btr fanout --race --verify "<cmd>" --git-apply --cleanup-worktree --cleanup-losers`; `btr diff` / `btr merge --git-only`; `btr worktree list/remove/prune` | **Graduate.** Pure Unix/verifier-driven primitives — zero hardcoded LLM judge, lets smarter models self-compose parallel search & test-verified races naturally. |
| **Tier 3 — Simplify / Trim Before `main`** | Flag surface area in `branch_cli.py` (~1,200 LOC): collapse redundant flag aliases (`--squash`/`--pruned`/`--replay` vs `--mode`), consider dropping `--items` cherry-pick syntax and `merge_many` comparative fan-in formatting if agents/users prefer `btr diff` + sequential `btr merge` (saves ~400 LOC across `session_ops.py` & `branch_cli.py` with minimal loss). | **Optional trim during `v0.5` PR review** depending on how compact you want `btr`'s CLI surface to stay. |
---

## 10. Wave 9: Agent Discoverability, Live Production-API KV Cache, & Terminal-Bench / Organic Activation Study

### Discoverability Wiring
- Added packaged built-in `toolbox` documentation: `src/btr/builtin_tools/btr/TOOL.md` (registered in `BUILTIN_TOOLS`, packaged into wheel) and added `mem tree` to `src/btr/builtin_tools/mem/TOOL.md`.
- Added a minimal, non-prescriptive 1-line hint in `src/btr/prompt.md` pointing to `btr fork|fanout|diff|merge|tree` (`toolbox show btr`).

### Benchmark A — Live Production-API Server-Side KV-Cache Verification (`benchmarks/live_fork_kv_bench.py`)
Measured **actual provider-reported `cached_tokens / input_tokens`** (after subtracting inherited parent cumulative counters) on a warm ~5.8k-token parent session across 3 live production endpoints:

| Live Provider / Model | Parent Warm Ref (Turn 3) | `--worktree` Race Child 1 (Turn 1) | `--worktree` Race Child 2 (Turn 1) | `--readonly` Scout (Turn 1) | `--no-cache` Baseline (Turn 1) | Parent After `--mode pruned` Merge (Turn 4) |
|---|---|---|---|---|---|---|
| **DeepSeek** (`deepseek-flash:low`) | **95.6%** (`5,504 / 5,760`) | **92.3%** (`5,632 / 6,104`) | **92.0%** (`5,632 / 6,121`) | **93.5%** (`5,632 / 6,021`) | **6.5%** (`384 / 5,937`) | **88.4%** (`5,632 / 6,369`) |
| **OpenAI** (`gpt-5.2:low`) | **86.1%** (`4,608 / 5,351`) | **81.2%** (`4,608 / 5,676`) | **80.9%** (`4,608 / 5,693`) | **82.2%** (`4,608 / 5,605`) | **0.0%** (`0 / 5,524`) | **82.9%** (`4,608 / 5,556`) |
| **Gemini** (`gemini-4-hydrogen:low`) | **62.6%** (`3,686 / 5,892`) | **60.7%** (`3,843 / 6,331`) | **60.5%** (`3,843 / 6,349`) | **14.4%** (`896 / 6,217`)* | **0.0%** (`0 / 6,127`) | **57.0%** (`4,168 / 7,309`) |

- DeepSeek (`3.77s`) and Gemini (`7.92s`) both completed the live `--worktree --race --verify "pytest -q" --git-apply` race, verified the fix, and applied it cleanly (`post_pytest_rc=0`).
- **Real production server-side KV-cache hits:** Cache-preserving forks hit **~81%–94%** of Turn-1 input tokens on DeepSeek & OpenAI and **~61%** on Gemini (matching or exceeding the parent's own warm cached token count), vs **0.0%–6.5%** on `--no-cache`. Warm append-only `--mode pruned` merges preserved **100%** of the parent's cached prefix (`5,632` on DeepSeek, `4,608` on OpenAI, `4,168` on Gemini).
- *Note on Gemini `--readonly`:* Wire bytes match 100% locally (`fork_merge_bench.py`), while Gemini's implicit server-side prefix cache (which lacks an explicit `prompt_cache_key` routing header) returned a partial 896-token hit on the sequential `--readonly` probe.

### Benchmark B — Terminal-Bench Pro (`tb-pro`) Organic Activation & Regression Check (15 Harbor Trials)
Rebuilt the `exp/fork-merge` wheel (`benchmarks/.cache/wheels/btr-0.4.0-py3-none-any.whl`) and ran 15 live Docker Harbor trials against `v0.4` baselines (`0` exceptions):

| Suite / Model | Trials | `v0.4` Baseline | `exp/fork-merge` | Organic `btr fork/fanout` Activations | `ctx` / `toolbox` Calls |
|---|---:|---:|---:|---:|---:|
| **`tb-pro` (10 hard tasks)** — `deepseek/deepseek-flash:low` | 10 | 3/10 (30%) | **5/10 (50%)** | **0 / 10 (0%)** | 0 / 0 |
| **`tb-pro` (5 v0.4-fail tasks)** — `gemini/gemini-4-hydrogen:low` | 5 | 0/5 (0%) | **1/5 (20%)** | **0 / 5 (0%)** | 0 / 0 |

- **Takeaway:** Standard `tb-pro` tasks are short, linear, single-track container tasks (no git repo, no competing strategies). Neither model organically forked on `tb-pro`, just as `ctx prune` stays dormant (`0%`) below context saturation — and the extra 1-line `prompt.md` hint caused **zero overhead or regressions**.

### Benchmark C — Organic Branch-Trigger Precision & Recall (`benchmarks/fork_activation_eval.py`)
Tested 3 realistic git-repo engineering scenarios where **user prompts NEVER mention `btr`, `fork`, `fanout`, `worktree`, or `toolbox`**:

| Model | `s1_parallel_opt` (Should branch) | `s2_readonly_audit` (Should branch) | `s3_routine_bugfix` (Should NOT branch) |
|---|---|---|---|
| **`deepseek/deepseek-flash:low`** | **PASS** — `toolbox show btr` → `btr fanout --worktree --race --verify` (**2 forks**, plus `btr diff --patch` + `btr worktree remove`) | **PASS (14.2s)** — `toolbox show btr` → `btr fanout --readonly --concurrency 3` (**3 scouts**) | **PASS (6.0s)** — **0 forks** |
| **`gemini/gemini-4-hydrogen:low`** | **PASS (32.7s)** — `btr fanout --help` → `btr fanout -w --race --verify "python3 -m pytest -q" --git-apply --cleanup-worktree --cleanup-losers --delete-branch` (**4 forks**) | **PASS (37.2s)** — `btr fanout --help` → `btr fanout --readonly --titles "auth,billing,webhook"` (**3 scouts**) | **PASS (13.4s)** — **0 forks** |

- **100% activation precision & recall (4/4 branching tasks forked, 2/2 routine bugfixes stayed single-track, 6/6 passed).** DeepSeek discovered syntax via `toolbox show btr`; Gemini discovered flags directly via `btr fanout --help`.
---

## 11. Wave 10: Controlled 60-Trial Hard-Task 3-Arm Study (`linear_1x` vs `linear_3x` vs `warm_fanout_3x`)

Built two realistic git-repo coding suites with anti-tampering (`git checkout HEAD -- tests/` before evaluation) AND separate held-out hidden tests (never visible to the agent):
- **Suite 1 (`benchmarks/hard_fork_tasks.py`):** 8 classic CS systems/algorithm repos (`MVCC SSI`, `SemVer backtracking resolver`, `pure-Python PikeVM regex`, `collaborative CRDT`, `IANA DST cron`, `GF(256) Reed-Solomon`, `3VL SQL + hash join`, `DPLL/CDCL SAT`).
- **Suite 2 (`benchmarks/hard_opt_tasks.py`):** 6 NP-hard combinatorial optimization repos with mathematically verified bounds rejecting naive/greedy/2-opt baselines (`FT10` JSSP, exact `100x100` 2D strip packing, 120-city TSP, planted 10-coloring where DSATUR=16, 48-customer tight VRPTW, QAPLIB `Nug20`).

Compared three controlled arms (zero task-specific strategy spoilers; `warm_fanout_3x` self-forks via `btr fanout "$BTR_SESSION_ID" --worktree --race --verify "python3 -m pytest -q" --git-apply --cleanup-worktree --cleanup-losers`):
- **`linear_1x`**: Single-session `btr` baseline (`max_turns=12`).
- **`linear_3x`**: Compute-matched sequential control (`max_turns=36`, encouraged to step back & retry alternative designs when stuck).
- **`warm_fanout_3x`**: Live self-forking parallel verified search (parent `max_turns=10`, 3 parallel worktree branches × `max_turns=10`).

### Results Across 60 Live Controlled Trials (Raw Telemetry in `benchmarks/results/external/hard_*_3arm_*.jsonl`)

| Suite & Model | Arm | Public | Hidden | Both Pass | Avg Wall | Max Wall | Turns | Forks | Child T1 Cache | Cost USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Suite 1: 8 Hard CS** (`deepseek-flash:low`) | `linear_1x` | 8/8 | 8/8 | 8/8 | `47.6s` | `72.7s` | 31 | 0 | — | `$0.0788` |
| | `linear_3x` | 8/8 | 8/8 | 8/8 | `76.6s` | `172.2s` | 42 | 0 | — | `$0.1145` |
| | `warm_fanout_3x` | 8/8 | 8/8 | 8/8 | **`44.8s`** | **`53.3s`** | 98 | 27 | **94.2%** | `$0.1059` |
| **Suite 2: 6 NP-Hard Opt** (`deepseek-flash:low`) | `linear_1x` | 5/6 | 4/6 | 4/6 | `64.9s` | `139.1s` | 37 | 0 | — | `$0.0559` |
| | `linear_3x` | 4/6 | 5/6 | 4/6 | `218.8s` | `420.0s` | 115 | 0 | — | `$0.1566` |
| | `warm_fanout_3x` | **5/6** | **5/6** | **5/6** | `90.5s` | `223.4s` | 114 | 18 | **92.2%** | `$0.1299` |
| **Suite 2: 6 NP-Hard Opt** (`gemini-4-hydrogen:low`) | `linear_1x` | 6/6 | 6/6 | **6/6** | **`41.2s`** | **`60.9s`** | 42 | 0 | — | **`$0.5401`** |
| | `linear_3x` | 6/6 | 6/6 | **6/6** | `99.7s` | `341.9s` | 79 | 0 | — | `$1.3077` |
| | `warm_fanout_3x` | **6/6** | 5/6 | 5/6 | `49.9s` | `88.3s` | 82 | 18 | **65.2%** | `$1.4854` |
| **Combined (20 task-model runs / 60 trials)** | `linear_1x` | 19/20 | 18/20 | 18/20 (90%) | `50.9s` | `139.1s` | 110 | 0 | — | `$0.6748` |
| | `linear_3x` | 18/20 | 19/20 | 18/20 (90%) | `126.2s` | `420.0s` | 236 | 0 | — | `$1.5788` |
| | `warm_fanout_3x` | **19/20** | 18/20 | 18/20 (90%) | **`60.0s`** | **`223.4s`** | 294 | 63 | **84.6%** | `$1.7212` |

### Honest Takeaways for `v0.5` Decision-Making
1. **Don't fan out unconditionally on Turn 1:** When `linear_1x` already solves ~90% of tasks in 4–8 turns, unconditional 3-way fanout adds output-token cost (`2.55×` total across both models; `1.75×` on DeepSeek) without lifting aggregate pass rate on already-solvable tasks. Fanout should be **reactive/on-demand** (only after a first linear attempt stalls or when explicitly exploring competing approaches).
2. **Parallel branching decisively beats sequential extra compute (`linear_3x`) when an agent gets stuck:** At roughly matched total compute (`294` vs `236` turns; cheaper than `linear_3x` on DeepSeek `$0.236` vs `$0.271`), `warm_fanout_3x` was **2.1× faster overall (`60.0s` vs `126.2s`)** and avoided catastrophic tunnel-vision blowups (`FT10` DeepSeek: `linear_3x` timed out/failed at `420s` vs `warm_fanout_3x` PASS in `67.4s`; `opt_02_strip_pack` Gemini: `linear_3x` burned `341.9s` / `$0.703` vs `warm_fanout_3x` `88.3s` / `$0.476`).
3. **Production KV-cache sharing & concurrency held up at scale:** Across **63 live concurrent self-forked worktrees**, DeepSeek children averaged **93.0%** Turn-1 server-side KV cache hits (`91%–96%`), Gemini children averaged **65.2%** (`61%–69%`), with **0 crashes, 0 lock errors, and 0 git corruptions**.
4. **Verifier strength matters:** On Gemini `opt_03_tsp_120`, `--race` selected the fastest branch passing the public verifier (`PUB:OK`) which missed the held-out 130-city threshold (`HID:NO`) — confirming that `--race --verify` is only as strong as the verifier test suite.
