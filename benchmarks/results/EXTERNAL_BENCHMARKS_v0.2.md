# `btr v0.2` External Benchmark Study (`btr` vs Native Linux `agy`)

**Date:** `2026-12-18` – `2026-12-19`  
**Branch:** `benchmarks`  
**Host:** macOS `26.6.2` (`arm64`, 12-core Apple Silicon, 16 GB RAM), Colima (`4 CPU / 8 GB RAM / vz + Rosetta`), `harbor 0.30.0`  
**Harnesses compared (100% apples-to-apples, same container, same binary `agy 1.6.1`, same model):**
- **`btr-linux-agy` (`btr 0.2.0`):** ~200-word prompt, 1 shell tool (`bash -c` with `stdin=DEVNULL`, spill-to-disk truncation), editable `transcript.json`, SQLite + FTS5 `mem`, packaged `toolbox`. Installed cleanly inside each Harbor container via cached static `uv` + isolated Python `3.13` (`/tmp/btr-bench/venv`) + cached Linux `agy 1.6.1`.
- **`agy-native-linux` (native `agy 1.6.1`):** Full Antigravity CLI (~15k-token system prompt, ~15+ specialized file/grep/edit/command tools) using the exact same cached Linux `agy 1.6.1` binary and OAuth credentials.

**Saved raw data (`benchmarks/results/external/`):**
- [tb2_hydrogen_5task.jsonl](external/tb2_hydrogen_5task.jsonl) — Terminal-Bench 2.0 (5 tasks, `gemini-4-hydrogen-low`, 10 container trials)
- [tb2_neon_5task.jsonl](external/tb2_neon_5task.jsonl) — Terminal-Bench 2.0 (5 tasks, `gemini-4-neon-medium`, 10 container trials)
- [compilebench_neon_3task.jsonl](external/compilebench_neon_3task.jsonl) — CompileBench 1.0 (3 tasks, `gemini-4-neon-medium`, 6 container trials)
- [tbpro_neon_4hard.jsonl](external/tbpro_neon_4hard.jsonl) — Terminal-Bench Pro 1.0 (4 Hard tasks, `gemini-4-neon-medium`, 8 container trials)
- [longmemeval_neon_10q.jsonl](external/longmemeval_neon_10q.jsonl) — LongMemEval-S (10 balanced questions across 5 memory categories, `gemini-4-neon-medium`, 20 trials)

**Runners:** [benchmarks/harbor_agents.py](../harbor_agents.py), [benchmarks/longmemeval_runner.py](../longmemeval_runner.py)

---

## 1. Executive Summary (`gemini-4-neon-medium`, 22 Tasks / 44 Trials, 0 Exceptions)

| Benchmark | Solve (`btr` vs `agy`) | Turns (`btr` vs `agy`) | Tools (`btr` vs `agy`) | Total Input Tok (`btr` vs `agy`) | Uncached Input (`btr` vs `agy`) | Out+Think Tok (`btr` vs `agy`) | Wall Time (`btr` vs `agy`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Terminal-Bench 2.0** (5 tasks) | 4/5 vs 4/5 (80%) | **57** vs 88 | **83** vs 119 | **1,216,323** vs 2,606,027 (**2.14×**) | **222,257** vs 299,077 (-25.7%) | **52,746** vs 55,013 | **751.3s** vs 813.9s (-7.7%) |
| **CompileBench 1.0** (3 tasks) | 3/3 vs 3/3 (100%) | **36** vs 55 | **45** vs 59 | **421,551** vs 1,257,491 (**2.98×**) | **146,860** vs 236,545 (-37.9%) | **17,529** vs 21,868 | 1,541.7s vs **1,421.6s** (+8.4%) |
| **Terminal-Bench Pro** (4 Hard) | 2/4 vs 2/4 (50%) | **32** vs 37 | **34** vs 42 | **391,127** vs 758,409 (**1.94×**) | **138,712** vs 200,097 (-30.7%) | 76,119 vs **73,467** | 449.4s vs **417.5s** (+7.6%) |
| **LongMemEval-S** (10q, ~115k hist) | 9/10 vs 9/10 (90%) | **37** vs 49 | 64 vs **51** | **300,551** vs 1,048,054 (**3.49×**) | **162,489** vs 295,459 (-45.0%) | **21,761** vs 32,568 | **262.8s** vs 311.0s (-15.5%) |
| **GRAND TOTAL (22 tasks / 44 trials)** | **18/22 vs 18/22 (81.8%)** | **162 vs 229 (-29.3%)** | **226 vs 271 (-16.6%)** | **2.33M vs 5.67M (2.43× fewer)** | **670k vs 1.03M (-35.0%)** | **168k vs 183k (-8.1%)** | **3,005.2s vs 2,964.0s (+1.4%)** |

*(Additional `gemini-4-hydrogen-low` Terminal-Bench 2.0 run, 5 tasks / 10 trials: `btr` **2/5 (40%)** vs `agy` **2/5 (40%)**, wall **387.5s** vs **808.7s** [2.1× faster because `agy` hung 9m on `apt-get`], input tokens **435,738** vs **829,074** [1.90× fewer]. Total across all external experiments: **54 trials, 0 `btr` harness crashes**.)*

### Headline Conclusions
1. **Zero capability loss from Bitter-Lesson minimalism:** On `gemini-4-neon-medium`, `btr` matched native `agy` on **every single one of the 22 tasks (`18/22` vs `18/22`)** — including hitting the exact same failure lines on `terminal-bench-pro` and `configure-git-webserver`.
2. **2.43× fewer total input tokens (-3.34M tokens) and 35% fewer full-price uncached tokens:** Skipping native `agy`'s ~15k-token system prompt and 15+ tool schemas saved tokens on **22 of 22 tasks** while cutting LLM round trips by **29.3%**.
3. **SQLite FTS5 `mem` decisively outperformed file-based search on LongMemEval-S:** Across ~470 past sessions (~1.15M tokens), `btr-mem` made **64 `mem` calls (100% of its tool calls)**, matched `9/10 (90%)` accuracy, ran **15.5% faster**, and used **3.49× fewer total input tokens**, **45.0% fewer uncached tokens**, and **33.2% fewer output+thinking tokens** — *even before compact `mem query` JSON formatting*.
4. **`transcript.json` editing fired 0 times across all 54 trials:** Peak single-turn context on coding tasks stayed between `23k` and `40k` tokens with `65%–89%` prefix caching, where pruning would break cache for no benefit. Self-editable transcripts (`ctx stats` / `ctx prune`) are specifically an interactive / 50–100+ turn long-session tool rather than a short single-shot benchmark lever.

---

## 2. Wall-Time & Speed Deep Dive

Looking only at the 22-task Neon sum (`3,005.2s` vs `2,964.0s`, `+1.4%`) hides what actually happened:

| Speed Metric (22 Neon Tasks) | `btr` | `agy-native` | Takeaway |
|---|---:|---:|---|
| **Tasks finished faster** | **14 / 22 (63.6%)** | 8 / 22 (36.4%) | `btr` wins on almost two-thirds of tasks |
| **Median task wall time** | **67.5s** | 77.4s | `btr` is ~10s faster on a typical task |
| **Median per-task delta** | **-5.7%** | — | Modest edge on typical tasks |
| **Total wall time (all 22 tasks)** | 3,005.2s | **2,964.0s** | +41.1s (+1.4%), effectively tied |
| **Total wall time excl. `coreutils-old-version` (21 tasks)** | **2,317.1s** | 2,437.8s | **`btr` is 120.8s faster (-5.0%)** |
| **Mean wall time per turn** | 18.55s/turn | **12.94s/turn** | `btr` batches more work per turn, plus CLI IPC overhead |

### Why Wall Time Is Close Despite 29% Fewer Turns and 2.43× Fewer Tokens
1. **Single Rosetta compilation outlier (`coreutils-old-version`):** `btr` spent **575.2s of its 688.1s** purely inside `make` compiling 2003 GNU coreutils under `amd64` Rosetta (`112.9s` LLM wait across 22 turns). Native `agy` ran `make -k -j$(nproc)` upfront to gather all errors in one pass (`526.2s` total), swinging the aggregate sum by `+161.9s`. On the other two CompileBench tasks (`curl-ssl`, `jq-static-musl`), `btr` was **20s faster on each**.
2. **Where `btr` is meaningfully faster:**
   - **Memory / multi-turn lookup (`LongMemEval-S`):** **-15.5% faster** (`262.8s` vs `311.0s`, faster on 7/10 questions) — FTS5 + SQL hits answers in 1–2 fewer round trips than grepping 50 text files.
   - **Shell-heavy sysadmin/debugging (`TB-2.0` Neon):** **-7.7% faster** (`751.3s` vs `813.9s`, faster on 4/5 tasks) — command batching collapses 2–3 separate tool calls into 1 shell turn.
   - **Hang resilience (`TB-2.0` Hydrogen):** **-52.1% faster (2.1× faster)** (`387.5s` vs `808.7s`) — `btr`'s `stdin=DEVNULL` + per-command timeout prevented native `agy`'s 8m37s `apt-get` background hang on `sqlite-with-gcov`.
3. **Why `btr` isn't 2× faster on code-heavy tasks (`TB-Pro` +7.6% slower):**
   - **Piggybacking on `agy` CLI:** `btr` still routes every model turn through `agy`'s Go daemon + `stream-json` IPC + transcript tailing, so it pays `agy`'s CLI overhead *plus* a tiny wrapper tax instead of calling a direct HTTP model API.
   - **Output-token dominance on large file generation:** On `python-prime-http-server` (`136.8s` vs `120.0s`, both 8 turns) and `implement-depgraph-dependency-resolver` (`156.5s` vs `145.4s`, both 9 turns), `btr` spent only `0.4s–1.0s` in shell execution; the `11s–17s` difference came from decoding ~18k–20k output/thinking tokens (plus JSON-escaping full Python files inside bash heredocs vs `agy`'s native `write_file`).

---

## 3. Per-Suite Breakdown Tables

### 3.1 Terminal-Bench 2.0 (`gemini-4-neon-medium`, 5 Tasks)

| Task (Difficulty) | `btr` | `agy` | Wall (`btr` vs `agy`) | Turns / Tools | Input Tok (`btr` vs `agy`) | Uncached In (`btr` vs `agy`) |
|---|---|---|---|---|---|---|
| `build-cython-ext` (medium) | PASS | PASS | 296.1s vs **293.2s** | **25/36** vs 33/57 | **648,660** vs 1,478,086 | **70,269** vs 106,899 |
| `fix-code-vulnerability` (hard) | PASS | PASS | **67.6s** vs 81.9s | **8/16** vs 15/17 | **133,401** vs 328,836 | 52,657 vs **52,103** |
| `polyglot-c-py` (medium) | PASS | PASS | **70.1s** vs 82.7s | **5/4** vs 8/7 | **26,118** vs 133,907 | **14,275** vs 31,206 |
| `sqlite-with-gcov` (medium) | PASS | PASS | **182.9s** vs 190.7s | **12/17** vs 17/17 | **290,415** vs 331,914 | **50,997** vs 55,297 |
| `configure-git-webserver` (hard) | FAIL | FAIL | **134.4s** vs 165.5s | **7/10** vs 15/21 | **117,729** vs 333,284 | **34,059** vs 53,572 |

### 3.2 Terminal-Bench 2.0 (`gemini-4-hydrogen-low`, 5 Tasks)

| Task (Difficulty) | `btr` | `agy` | Wall (`btr` vs `agy`) | Turns / Tools | Input Tok (`btr` vs `agy`) | Notes |
|---|---|---|---|---|---|---|
| `fix-code-vulnerability` (hard) | PASS | PASS | 30.2s vs **26.3s** | 8/12 vs 8/13 | **130,241** vs 145,036 | Both clean |
| `sqlite-with-gcov` (medium) | **PASS** | FAIL | **94.7s** vs 540.5s | 8/11 vs 5/4 | 101,120 vs 65,840 *(aborted)* | `agy` hung 8m37s in `apt-get` |
| `configure-git-webserver` (hard) | FAIL | **PASS** | 51.9s vs **46.5s** | 6/5 vs 11/16 | **41,933** vs 179,226 | `btr` skipped `openssh-server` |
| `build-cython-ext` (medium) | FAIL *(10/11)* | FAIL *(10/11)* | 193.1s vs **184.4s** | **13/18** vs 17/18 | **152,893** vs 400,929 | `btr` passed 11/11 in smoke run |
| `polyglot-c-py` (medium) | FAIL | FAIL | 17.6s vs **11.0s** | 4/3 vs 3/2 | **9,551** vs 38,043 | Both forgot `rm /app/polyglot/cmain` |

### 3.3 CompileBench 1.0 (`gemini-4-neon-medium`, 3 Tasks)

| Task (Difficulty) | `btr` | `agy` | Wall (`btr` vs `agy`) | `btr` Shell / LLM | Turns / Tools | Input Tok (`btr` vs `agy`) |
|---|---|---|---|---|---|---|
| `coreutils-old-version` (med, 2003 v5.0) | PASS | PASS | 688.1s vs **526.2s** | 575.2s / 112.9s | **22/21** vs 27/32 | **257,915** vs 716,445 |
| `curl-ssl` (med, TLS 1.2/1.3 + brotli/zlib/zstd) | PASS | PASS | **637.6s** vs 658.0s | 578.3s / 59.3s | **7/10** vs 17/15 | **92,822** vs 335,625 |
| `jq-static-musl` (hard, static musl) | PASS | PASS | **216.0s** vs 237.4s | 171.0s / 45.0s | **7/14** vs 11/12 | **70,814** vs 205,421 |

### 3.4 Terminal-Bench Pro 1.0 (`gemini-4-neon-medium`, 4 Hard Tasks)

| Task (Hard) | `btr` | `agy` | Wall (`btr` vs `agy`) | Turns / Tools | Input Tok (`btr` vs `agy`) | Uncached In (`btr` vs `agy`) |
|---|---|---|---|---|---|---|
| `debug-bst-segfault-with-gdb` | PASS | PASS | **67.3s** vs 75.1s | **8/8** vs 10/11 | **59,749** vs 179,070 | **23,337** vs 35,114 |
| `implement-depgraph-dependency-resolver` | PASS | PASS | 156.5s vs **145.4s** | **9/8** vs 9/11 | **128,536** vs 192,529 | **48,837** vs 82,870 |
| `python-prime-http-server` | FAIL | FAIL | 136.8s vs **120.0s** | 8/7 vs 8/7 | **104,509** vs 161,222 | 39,627 vs **39,013** |
| `recover-and-sanitize-git-db-credential` | FAIL | FAIL | 88.7s vs **77.0s** | **7/11** vs 10/13 | **98,333** vs 225,588 | **26,911** vs 43,100 |

### 3.5 LongMemEval-S (`gemini-4-neon-medium`, 10 Balanced Questions)

| # | Category | QID | Sessions | `btr-mem` | `agy-files` | Wall (`btr` vs `agy`) | `btr` `mem` Calls | Input Tok (`btr` vs `agy`) |
|---|---|---|---:|---|---|---|---:|---|
| 1 | `single-session-user` | `e47becba` | 53 | PASS | PASS | **17.9s** vs 22.0s | 6 | **18,412** vs 73,643 |
| 2 | `single-session-user` | `118b2229` | 45 | PASS | PASS | **16.6s** vs 28.9s | 5 | **20,239** vs 130,148 |
| 3 | `multi-session` | `0a995998` | 44 | FAIL | FAIL | **38.7s** vs 40.6s | 8 | **43,852** vs 131,858 |
| 4 | `multi-session` | `6d550036` | 47 | PASS | PASS | **65.3s** vs 77.8s | 8 | **69,871** vs 209,743 |
| 5 | `temporal-reasoning` | `gpt4_59149c77` | 48 | PASS | PASS | **16.6s** vs 17.7s | 6 | **24,494** vs 59,514 |
| 6 | `temporal-reasoning` | `gpt4_f49edff3` | 47 | PASS | PASS | **15.7s** vs 18.1s | 5 | **14,329** vs 53,229 |
| 7 | `knowledge-update` | `6a1eabeb` | 40 | PASS | PASS | 27.0s vs **16.9s** | 8 | **39,104** vs 71,414 |
| 8 | `knowledge-update` | `6aeb4375` | 47 | PASS | PASS | **20.6s** vs 45.5s | 6 | **23,414** vs 137,273 |
| 9 | `abstention` | `0862e8bf_abs` | 52 | PASS | PASS | 20.9s vs **20.1s** | 6 | **24,859** vs 85,644 |
| 10 | `abstention` | `15745da0_abs` | 50 | PASS | PASS | 23.5s vs **23.4s** | 6 | **21,977** vs 95,588 |

---

## 4. Infrastructure Lessons Learned & Next Experiments

1. **Container portability gotchas solved in [harbor_agents.py](../harbor_agents.py):**
   - Bare `ubuntu:24.04` images omit `ca-certificates` until verification → uploading `certifi`'s CA bundle with `SSL_CERT_FILE` fixes HTTPS across all containers with zero `apt-get`.
   - Many external task images ship Python 3.10–3.12 (not 3.13) → uploading cached static `uv` (`arm64`/`amd64`) installs isolated Python 3.13 + `btr` under `/tmp/btr-bench/venv` without touching task Python.
   - `terminal-bench-pro@1.0` Dockerfiles reference an unreachable Alibaba China mirror (`skylensage-registry.cn-hangzhou.cr.aliyuncs.com`) for `t-bench-ubuntu-24-04` and `t-bench-python-3-13` → locally tagging `ubuntu:24.04` and `python:3.13-slim` restored 4/4 oracle pass in 70s.
2. **Highest-leverage follow-ups to investigate on this branch:**
   - **Re-run LongMemEval-S after compact `mem query` (Bucket 1):** `mem query` currently pretty-prints JSON (`indent=2`); switching to compact JSON/TSV should drop `btr-mem`'s LongMemEval token cost another ~30–40%.
   - **Direct HTTP API provider speed test:** Removing `agy` CLI IPC overhead by calling Gemini API directly should unlock real wall-time speedups on code-generation tasks too, and allow head-to-head comparison against Harbor's `terminus-2` and `mini-swe-agent`.
   - **Multi-trial reliability (`k = 3`, `pass^3`):** Expand sample size on Terminal-Bench Pro and LongMemEval-S (e.g., 50 questions) to narrow variance bars.
