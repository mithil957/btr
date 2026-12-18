# `btr` 3-Tier Benchmarking & Evaluation Suite

This directory implements `btr`'s 3-tier evaluation pyramid so every harness change is backed by empirical data across **solve rate (`pass@1`)**, **reliability (`pass^k`)**, **token/cache economics**, **LLM vs shell latency**, and **`btr`-specific telemetry** (`transcript_edits`, `mem`, `toolbox`).

---

## Tier 1 — Fast Deterministic Offline Suite (`<5s`, `$0`)

Run on every edit:

```bash
uv run ruff check
uv run ty check
uv run pytest -v
```

Includes:
- Unit tests across every module (`shell`, `config`, `memory`, `importers`, `transcript`, `session`, `engine`, `session_ops`, `registry`, `cli`, `render`, `toolbox`).
- **Deterministic Replay Fixtures** (`tests/fixtures/replay/*.jsonl` via `btr.providers.ReplayProvider`) verifying AGY/Copilot usage & cache math, incremental delta sync, mid-turn transcript edits + `mem search` recall, and transient timeout retry.
- **Seeded Adversarial Fuzzing** of `extract_action_dict`, `parse_action_dict`, `render_markdown`, and `sanitize_terminal_text`, plus a consolidated `v0.1` security/integrity regression gate (`tests/test_tier1_replay_and_adversarial.py`).

---

## Tier 2 — Local `btr` Micro-Benchmark Suite (`benchmarks/tasks/`)

10 Harbor-shaped tasks (`task.toml`, `instruction.md`, `workspace/`, hidden `tests/test_verify.py`, `reference/oracle.sh`, optional `home_seed/`) across 4 categories:

| Category | Tasks | What it measures |
|---|---|---|
| `bugfix` | `01_bugfix_rate_limiter`, `02_refactor_csv_pipeline`, `03_cli_json_patcher` | Baseline coding, multi-file edits, shell turnaround |
| `long_horizon_recall` | `04_noisy_build_recall`, `05_multi_log_forensics`, `06_transcript_prune_recall` | 70 KB spillover truncation, log correlation, one-shot secret recall via `mem` |
| `toolbox` | `07_toolbox_vault_sign`, `08_toolbox_spec_lint` | Dynamic CLI tool discovery (`toolbox list` / `show`) and execution |
| `recovery` | `09_timeout_stuck_script`, `10_detached_server_probe` | Hang/timeout recovery, detached background server launch & clean shutdown |

### Running Tier 2

```bash
# 1. Verify all 10 tasks pass reference oracle offline ($0, ~1s)
uv run python -m benchmarks.runner --harness oracle

# 2. Run btr v0.2 locally on gemini-4-hydrogen-low (k=1 or k=3 for pass^3)
uv run python -m benchmarks.runner --harness btr --model gemini-4-hydrogen-low --trials 1 --out benchmarks/results/v02_local.jsonl

# 3. Run btr v0.2 with isolated Linux container via DockerShellExecutor + Colima
colima start
uv run python -m benchmarks.runner --harness btr --shell docker --model gemini-4-hydrogen-low --task 01_bugfix_rate_limiter --task 07_toolbox_vault_sign --out benchmarks/results/v02_colima.jsonl

# 4. Run native agy head-to-head on the exact same tasks & model
uv run python -m benchmarks.runner --harness agy --model gemini-4-hydrogen-low --out benchmarks/results/agy_native.jsonl

# 5. Run a v0.1 checkout/wheel via btr-cli for v0.1 vs v0.2 comparison
uv run python -m benchmarks.runner --harness btr-cli --btr-cmd "/path/to/v01-venv/bin/btr" --label btr-v0.1 --version-tag 0.1.0 --model gemini-4-hydrogen-low --out benchmarks/results/v01_local.jsonl

# 6. Summarize or compare any two JSONL runs
uv run python -m benchmarks.report summarize benchmarks/results/v02_local.jsonl
uv run python -m benchmarks.report compare benchmarks/results/v01_local.jsonl benchmarks/results/v02_local.jsonl
```

---

## Tier 3 — Colima `DockerShellExecutor` & Harbor / Terminal-Bench Adapter

### Host `agy` + Containerized Linux Shell Architecture

On macOS `arm64`, `/Users/mithil/.local/bin/agy` is a native macOS binary while benchmark sandboxes are Linux containers (`python:3.13-slim` on Colima `vz` + `virtiofs`). `DockerShellExecutor` (`src/btr/docker_shell.py`) cleanly bridges this boundary:

- Keeps `btr` + `agy` running on macOS host.
- Bind-mounts:
  - `host_workdir` → `/workspace`
  - `host_home` → `/btr_home`
  - host `btr` package dir (`Path(btr.__file__).parent`) → `/btr_src/btr:ro`
- Passes `PYTHONPATH=/btr_src`, `BTR_PYTHON=python3`, `BTR_HOME=/btr_home`, `BTR_MEMORY_DB=/btr_home/memory.db`, and mapped `PATH` (`tool_bin_dirs`) into `docker exec`.
- Because `~/.btr/bin/{mem,toolbox}` shims execute `exec "${BTR_PYTHON:-/pinned/python}" -m btr.<module> "$@"`, both `mem` (read-only over live WAL `memory.db`) and `toolbox` run natively inside Linux with zero container wheel installs.
- **Colima `virtiofs` path note:** Host paths bind-mounted into Colima must live under a VM-shared directory (`$HOME` or `/tmp/colima`), not macOS's unshared `/var/folders/...`. `benchmarks/runner.py` automatically places sandboxes under `benchmarks/.sandbox/`.

### Harbor Adapter (`benchmarks/harbor_adapter.py`)

`BtrHarborAgent` provides:
- `run_attached_container(...)` — attaches `DockerShellExecutor.attach(container_id, ...)` to a Harbor-managed container while driving the LLM from macOS host `agy`.
- `run(instruction, environment, context)` — executes `btr -p ... --json` directly inside a Linux Harbor container when `btr` is installed in the container image (e.g., via wheel + HTTP API provider).
