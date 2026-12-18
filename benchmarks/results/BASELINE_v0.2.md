# `btr v0.2` Empirical Baseline Report (`gemini-4-hydrogen-low`)

Captured on `2026-12-18` (macOS `arm64`, Colima `vz` + `virtiofs` with `python:3.13-slim`, model `gemini-4-hydrogen-low` via `/Users/mithil/.local/bin/agy`).

Raw JSONL logs and trajectories:
- `benchmarks/results/baseline_v01_local.jsonl` (`btr 0.1.0` from `main@2097318`)
- `benchmarks/results/baseline_v02_local.jsonl` (`btr 0.2.0` local `PosixBashExecutor`)
- `benchmarks/results/baseline_agy_native.jsonl` (native `agy` CLI)
- `benchmarks/results/baseline_v02_colima_smoke.jsonl` (`btr 0.2.0` + `DockerShellExecutor` on Colima)

---

## 1. `btr v0.1` vs `btr v0.2` (5 Tasks Across All 4 Categories)

| Metric | `btr-v0.1` | `btr-v0.2` | Delta (`v0.2 - v0.1`) |
| --- | --- | --- | --- |
| `pass@1` | 100.0% (5/5) | 100.0% (5/5) | +0.0 pp |
| Total Wall Time | 93.95s | 62.73s | **-31.22s (-33.2%)** |
| LLM Wait / Shell Exec | 69.66s / 24.29s | 61.69s / 0.97s | -7.97s / **-23.32s (25x faster shell)** |
| Turns / Tool Calls | 17 / 19 | 16 / 16 | -1 / -3 |
| Total Input Tokens | 45,050 | 43,054 | -1,996 |
| Cached Tokens (Hit Rate) | 7,587 (16.8%) | 7,212 (16.8%) | -0.1 pp |
| Output + Thinking Tokens | 5,240 | 5,360 | +120 |

**Key takeaway:** Moving POSIX shell execution from `bash -lc` to `bash -c` + async subprocess + `~/.btr/bin/` shims eliminated **23.3s** of login-shell overhead across 16 commands (`24.29s` → `0.97s`), making every single task faster end-to-end.

---

## 2. Head-to-Head: `btr v0.2` vs Native `agy` (Same 5 Tasks, Same Model)

| Metric | `btr-v0.2` | `agy-native` | Delta (`agy - btr`) |
| --- | --- | --- | --- |
| `pass@1` | 100.0% (5/5) | 100.0% (5/5) | +0.0 pp |
| Total Wall Time | **62.73s** | 67.92s | +5.19s |
| Turns / Tool Calls | **16 / 16** | 19 / 18 | +3 / +2 |
| Total Input Tokens | **43,054** | 256,255 | **+213,201 (6.0x more)** |
| Uncached Input Tokens | **35,842** | 98,410 | **+62,568 (2.75x more)** |
| Cached Tokens (Hit Rate) | 7,212 (16.8%) | 157,845 (61.6%) | +44.8 pp |
| Output + Thinking Tokens | **5,360** | 5,607 | +247 |

| Task | Category | `btr-v0.2` | `agy-native` | Wall (`btr` vs `agy`) | Input Tok (`btr` vs `agy`) |
| --- | --- | --- | --- | --- | --- |
| `01_bugfix_rate_limiter` | `bugfix` | 1/1 | 1/1 | 15.3s vs 13.3s | 13,393 vs 55,867 |
| `04_noisy_build_recall` | `long_horizon_recall` | 1/1 | 1/1 | 6.9s vs 7.6s | 4,227 vs 25,271 |
| `06_transcript_prune_recall` | `long_horizon_recall` | 1/1 | 1/1 | 12.7s vs 12.1s | 8,380 vs 56,582 |
| `07_toolbox_vault_sign` | `toolbox` | 1/1 | 1/1 | 14.0s vs 12.3s | 9,346 vs 64,018 |
| `09_timeout_stuck_script` | `recovery` | 1/1 | 1/1 | 13.8s vs 22.7s | 7,708 vs 54,517 |

**Key takeaway:** On `gemini-4-hydrogen-low`, `btr`'s ~200-word prompt + single shell tool matched native `agy`'s 100% solve rate while running **5.2s faster**, taking **fewer turns (16 vs 19)**, and using **6.0x fewer total input tokens** (**2.75x fewer uncached input tokens**).

---

## 3. Colima `DockerShellExecutor` & `BtrHarborAgent` Live Smoke Test

- **3-task managed `DockerShellExecutor` run (`01_bugfix_rate_limiter`, `04_noisy_build_recall`, `07_toolbox_vault_sign`):**
  - **3/3 PASS (100.0%)**, `46.34s` total wall time, **`1.16s` total shell exec across 14 `docker exec` calls** (~83ms/cmd inside Linux `python:3.13-slim`), `35,304` input tokens (`26.6%` cache hit rate), `toolbox` invoked twice inside the Linux container via bind-mounted `/btr_src/btr:ro` + `~/.btr/bin/` shims.
- **`BtrHarborAgent.run_attached_container()` smoke test (`03_cli_json_patcher`):**
  - **PASS**, `21.62s` wall time, `0.38s` shell exec across 5 tool calls, `13,899` input tokens (`38.3%` cache hit rate), verified against hidden `tests/test_verify.py`.
