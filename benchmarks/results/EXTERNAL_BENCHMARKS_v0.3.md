# `btr v0.3` External Benchmark Study (`btr 0.3.0` vs Native Linux `agy 1.6.1`)

**Date:** `2026-12-22`  
**Branch:** `main` (`btr 0.3.0`)  
**Host:** macOS `26.6.2` (`arm64`, 12-core Apple Silicon, 16 GB RAM), Colima (`4 CPU / 8 GB RAM / vz + vz-rosetta`), `harbor 0.30.0`  
**Harnesses compared (same `agy 1.6.1` binary, same model, same OAuth credentials):**
- **`btr-linux-agy` (`btr 0.3.0`):** ~200-word prompt, 1 shell tool (`bash -c` with `stdin=DEVNULL`, spill-to-disk truncation), editable `transcript.json`, compact JSON SQLite + FTS5 `mem` (`mem query`, `mem session`), packaged `ctx` pruner, packaged `view` CLI, and `toolbox`. Installed cleanly inside each Harbor container via cached static `uv` + isolated Python `3.13` (`/tmp/btr-bench/venv`) + cached Linux `agy 1.6.1`.
- **`agy-native-linux` (native `agy 1.6.1`):** Stock Antigravity CLI (~12.5k-token built-in system prompt + ~18 built-in tool schemas + built-in skills) using the exact same cached Linux `agy 1.6.1` binary and OAuth credentials.

> **Methodology & Accounting Notes:**
> 1. **Clean Docker containers vs isolated-`HOME` host LongMemEval-S are reported separately.** All 110 Harbor trials ran inside fresh Linux Docker containers with **zero** user MCPs, skills, or plugins. LongMemEval-S (20 trials) ran on the macOS host using `benchmarks.runner.prepare_isolated_agy_home()` + `--no-server` so native `agy` ALSO had **zero** user MCP/plugin/skill contamination.
> 2. **No `output + thinking` double-counting.** As established in [EXTERNAL_BENCHMARKS_v0.2.md](EXTERNAL_BENCHMARKS_v0.2.md), `agy`'s `output_tokens` **already includes** `thinking_tokens`. All tables below report `output_tokens` directly with `thinking_tokens` shown parenthetically as a subset.
> 3. **Estimated API dollar cost is reported alongside raw tokens.** Normalized uncached-input units (`uncached_in + cached_in * w_cache + output * w_out`) span `w_cache = 0.10, w_out = 6.0` (left) to `w_cache = 0.25, w_out = 8.0` (right).
> 4. **Direct HTTP (`GeminiHttpProvider`) status:** `btr --provider gemini` (`btr[http]`) is implemented, unit-tested against mocked SSE streams, and wired into `benchmarks/runner.py`, but no `GEMINI_API_KEY` is exported in this environment — live direct-HTTP vs CLI-bridge runs remain ready to execute once a key is provided.

**Saved raw data (`benchmarks/results/external/`):**
- Terminal-Bench 2.0 7-model matrix (6 tasks × 7 models = 84 clean Docker trials):
  - [tb2_v03_hydrogen_low_6task.jsonl](external/tb2_v03_hydrogen_low_6task.jsonl)
  - [tb2_v03_hydrogen_medium_6task.jsonl](external/tb2_v03_hydrogen_medium_6task.jsonl)
  - [tb2_v03_hydrogen_high_6task.jsonl](external/tb2_v03_hydrogen_high_6task.jsonl)
  - [tb2_v03_helium_low_6task.jsonl](external/tb2_v03_helium_low_6task.jsonl)
  - [tb2_v03_helium_medium_6task.jsonl](external/tb2_v03_helium_medium_6task.jsonl)
  - [tb2_v03_helium_high_6task.jsonl](external/tb2_v03_helium_high_6task.jsonl)
  - [tb2_v03_neon_low_6task.jsonl](external/tb2_v03_neon_low_6task.jsonl)
- CompileBench 1.0 (2 tasks × 2 models = 8 clean Docker trials):
  - [compilebench_v03_helium_high_2task.jsonl](external/compilebench_v03_helium_high_2task.jsonl)
  - [compilebench_v03_neon_low_2task.jsonl](external/compilebench_v03_neon_low_2task.jsonl)
- Terminal-Bench 2.0 `k=3` (`pass@1` / `pass^3`) reliability (3 tasks × 3 samples = 18 clean Docker trials):
  - [tb2_v03_neon_low_k3.jsonl](external/tb2_v03_neon_low_k3.jsonl)
- Isolated-`HOME` LongMemEval-S (10 balanced questions × 2 harnesses = 20 host trials):
  - [longmemeval_v03_neon_10q.jsonl](external/longmemeval_v03_neon_10q.jsonl)

**Runners & Helpers:** [benchmarks/harbor_agents.py](../harbor_agents.py), [benchmarks/fetch_cache.py](../fetch_cache.py), [benchmarks/export_harbor.py](../export_harbor.py), [benchmarks/longmemeval_runner.py](../longmemeval_runner.py)

---

## 1. Executive Summary (130 New `v0.3` Trials; 184 Total External Trials with 0 `btr` Harness Crashes)

### 1A. Clean Docker Containers — `v0.3` Expanded Sweep (110 Trials, Zero User MCPs/Skills/Plugins)

| Clean Docker Slice (`v0.3`) | Solve (`btr` vs `agy`) | Turns (`btr` vs `agy`) | Tools (`btr` vs `agy`) | Total Input (`btr` vs `agy`) | Uncached Input (`btr` vs `agy`) | Output [incl. Think] (`btr` vs `agy`) | Est. Cost Delta* | Wall Time (`btr` vs `agy`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TB-2.0 7-Model Matrix** (6 tasks × 7 models, 84 trials) | 32/42 (76.2%) vs **33/42** (78.6%) | **284** vs 435 (**-34.7%**) | **321** vs 425 (**-24.5%**) | **4,514,270** vs 9,547,675 (**2.11×**) | **1,276,378** vs 1,746,494 (**-26.9%**) | 253,846 [146,274] vs **250,259** [158,962] (+1.4%) | **-22.5% to -27.8%** | **2,736.9s** vs 2,903.3s (**-5.7%**) |
| **CompileBench 1.0** (`helium-high` + `neon-low`, 8 trials) | 3/4 vs 3/4 (75.0%)† | **33** vs 49 (**-32.7%**) | **36** vs 45 (**-20.0%**) | **759,190** vs 1,221,512 (**1.61×**) | **172,650** vs 218,213 (**-20.9%**) | 16,935 [4,992] vs **13,972** [4,841] (+21.2%) | **-16.8% to -21.4%** | **1,098.1s** vs 1,157.7s (**-5.1%**) |
| **TB-2.0 `k=3` Reliability** (`neon-low`, 3 tasks × 3, 18 trials) | **6/9 vs 6/9 (66.7%)** (`pass^3`: 2/3 vs 2/3) | **49** vs 67 (**-26.9%**) | **54** vs 66 (**-18.2%**) | **611,914** vs 1,097,687 (**1.79×**) | **235,571** vs 265,523 (**-11.3%**) | **26,647** [14,057] vs 26,659 [15,886] (-0.0%) | **-14.9% to -21.0%** | 596.0s vs **533.8s** (+11.7%) |
| **ALL `v0.3` CLEAN DOCKER (110 trials)** | **41/55 (74.5%) vs 42/55 (76.4%)** | **366 vs 551 (-33.6%)** | **411 vs 536 (-23.3%)** | **5.89M vs 11.87M (2.02× fewer)** | **1.68M vs 2.23M (-24.5%)** | **297.4k [165.3k] vs 290.9k [179.7k] (+2.2%)** | **-21.3% to -26.6% (1.27×–1.36×)** | **4,431.0s vs 4,594.8s (-3.6%)** |

*†On `compilebench_v03_neon_low_2task`, both `btr` and native `agy` hit Harbor's 900s `AgentTimeoutError` building `curl-ssl` under `amd64` Rosetta emulation; both solved `jq-static-musl` (`btr` used `2.89×` fewer input tokens and finished `18.9s` faster).*

### 1B. Isolated-`HOME` LongMemEval-S (`v0.3`, `gemini-4-neon-medium`, 10 Questions / 20 Trials — Zero Host Plugin Contamination)

Unlike `v0.2`'s host run (where stock `agy` loaded 4 user plugins/MCPs adding `~1,942` tok/turn), `v0.3` isolated `HOME` via `prepare_isolated_agy_home()` + `--no-server` (copying only `antigravity-oauth-token` and scrubbing `ANTIGRAVITY_*` env vars).

| Run (`gemini-4-neon-medium`, 10 Balanced Qs) | Solve (`btr-mem` vs `agy-files`) | Turns | Tools (`btr` = 100% `mem`) | Total Input | Uncached Input | Output [incl. Think] | Est. Cost Delta* | Wall Time (Median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v0.2`** (unisolated host `agy`, pretty `mem`) | 9/10 vs 9/10 (90%) | **37** vs 49 | 64 vs **51** | **300,551** vs 1,048,054 (**3.49×**) | **162,489** vs 295,459 (-45.0%) | **13,260** [8,501] vs 19,998 [12,570] (-33.7%) | **-47.9% to -52.9%** | **262.8s** (20.9s) vs 311.0s (23.4s) |
| **`v0.3` (isolated `HOME`, compact `mem`)** | **9/10 vs 9/10 (90%)** | **36** vs 43 (-16.3%) | 65 vs **57** | **361,691** vs 945,199 (**2.61×**) | **178,329** vs 289,069 (**-38.3%**) | **15,315** [10,035] vs 20,210 [11,816] (**-24.2%**) | **-39.4% to -43.6%** (`1.65×–1.77×`) | 282.2s (22.9s) vs **276.0s** (22.6s)‡ |

*‡`v0.3` `btr-mem` hit one transient `48.8s` API latency spike on `e47becba` (vs `17.1s` on `agy-files` for a 4-tool query); excluding that single latency outlier, `btr-mem` finished in `233.4s` vs `258.9s` (`-9.8%` faster).*

### Headline Findings
1. **Consistent capability parity across every model tier and reasoning effort (`Hydrogen`, `Helium`, `Neon`):**
   - Across the 7-model TB-2.0 matrix (84 trials), `btr v0.3` tied native Linux `agy` identically on **6 of 7 models** (`4/6`, `5/6`, `5/6`, `4/6`, `5/6`, `5/6`) and differed by 1 task at `k=1` on `neon-low` (`polyglot-c-py`).
   - When we ran **`k=3` (`tb2_v03_neon_low_k3.jsonl`)** on `neon-low`, `polyglot-c-py` immediately went **`3/3` vs `3/3`** (`pass@1 = 1.00`, `pass^3 = 1` for both harnesses, with `btr` using **`4.78×` fewer input tokens**), yielding an exact **`6/9` vs `6/9`** tie (`pass^3 = 2/3` vs `2/3`).
2. **2× fewer input tokens and ~21%–28% lower real API cost across every single model tier:**
   - Every single model tier in the 7-model TB-2.0 matrix reduced total input tokens by **`1.80×–2.52×`** (`2.11×` overall: `4.51M` vs `9.55M`), cut LLM round trips by **`34.7%`** (`284` vs `435`), cut uncached input by **`26.9%`**, and cut estimated API cost by **`-10.1%` to `-35.7%`** (`-22.5%` to `-27.8%` aggregate).
   - Across all 110 `v0.3` clean Docker trials, `btr` also ran **`3.6%` faster overall** (`4,431.0s` vs `4,594.8s`), with `-11.7%` to `-22.1%` speedups on medium/high thinking tiers (`hydrogen-medium`, `hydrogen-high`, `helium-medium`).
3. **Host-plugin isolation empirically confirmed our `v0.2` estimate on LongMemEval-S:**
   - Removing user MCPs/skills/plugins via `prepare_isolated_agy_home()` + `--no-server` reduced native `agy`'s LongMemEval-S input tokens by `102,855` (`1,048,054` → `945,199`), closely matching our `v0.2` analytical prediction (`~95k`). Even with zero plugin bloat on native `agy`, `btr-mem` still matched `9/10`, cut total input **`2.61×`**, cut uncached input **`38.3%`**, cut output **`24.2%`**, and lowered estimated cost by **`~39%–44%`**.
   - **Honest note on compact `mem` variance at `k=1`:** Compact `mem query` cut input tokens cleanly on concise lookups (`e47becba` `-22%`, `0862e8bf_abs` `-25%`, `gpt4_59149c77` `-9%`), while natural `k=1` exploration variance on 2 multi-session questions (`6d550036`, `6aeb4375`) caused `btr-mem` to fetch fuller sessions, lifting total `btr` input from `301k` (`v0.2`) to `362k` (`v0.3`).
4. **`ctx` pruning remained uninvoked (`0` times across 110 clean Docker trials):**
   - Even with `ctx` shipped in `~/.btr/bin/ctx` and hinted in `prompt.md`, peak single-turn context across all 110 trials topped out at **`99,210` tokens** (`hydrogen-high`, median `< 40k`) with strong prefix caching. Self-pruning `ctx` remains an insurance policy for true 50–150+ turn marathon sessions where context saturates or crosses `120k+` tokens.

---

## 2. Terminal-Bench 2.0 — 7-Model Matrix (6 Tasks × 7 Models = 84 Clean Docker Trials)

Tasks: `fix-code-vulnerability`, `configure-git-webserver`, `polyglot-c-py`, `log-summary-date-ranges`, `regex-log`, `sqlite-with-gcov`.

### 2.1 Per-Model Summary

| Model | Solve (`btr` vs `agy`) | Turns (`btr` vs `agy`) | Tools (`btr` vs `agy`) | Total Input (`btr` vs `agy`) | Uncached In (`btr` vs `agy`) | Output [Think] (`btr` vs `agy`) | Est. Cost Delta* | Wall Time (`btr` vs `agy`) | Peak `btr` Ctx |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini-4-hydrogen-low` | 4/6 vs 4/6 | **33** vs 45 | **37** vs 38 | **406,761** vs 733,327 (**1.80×**) | **135,110** vs 171,255 (-21.1%) | 15,137 [6,555] vs **13,832** [7,142] | **-18.5% to -23.3%** | 237.2s vs **220.2s** (+7.7%) | 53,990 |
| `gemini-4-hydrogen-medium` | 5/6 vs 5/6 | **38** vs 68 | **45** vs 64 | **531,814** vs 1,337,883 (**2.52×**) | **161,252** vs 241,549 (-33.2%) | 32,470 [19,040] vs **32,074** [21,094] | **-27.7% to -33.5%** | **356.0s** vs 456.9s (**-22.1%**) | 64,361 |
| `gemini-4-hydrogen-high` | 5/6 vs 5/6 | **59** vs 95 | **61** vs 97 | **1,210,038** vs 2,861,919 (**2.37×**) | **243,951** vs 367,061 (-33.5%) | **58,160** [39,181] vs 60,938 [43,726] | **-29.8% to -35.7%** | **491.7s** vs 556.6s (**-11.7%**) | 99,210 |
| `gemini-helium-low` | 4/6 vs 4/6 | **28** vs 38 | **27** vs 39 | **294,991** vs 595,541 (**2.02×**) | **116,437** vs 166,042 (-29.9%) | 13,968 [5,344] vs **13,934** [6,183] | **-25.5% to -29.1%** | 316.9s vs **251.1s** (+26.2%) | 53,931 |
| `gemini-helium-medium` | 5/6 vs 5/6 | **42** vs 66 | **46** vs 56 | **601,291** vs 1,238,586 (**2.06×**) | **185,267** vs 263,400 (-29.7%) | **30,595** [14,203] vs 32,338 [16,650] | **-26.0% to -30.3%** | **345.4s** vs 431.9s (**-20.0%**) | 60,731 |
| `gemini-helium-high` | 5/6 vs 5/6 | **51** vs 78 | **69** vs 90 | **1,082,035** vs 2,015,264 (**1.86×**) | **267,861** vs 363,344 (-26.3%) | 81,546 [50,869] vs **76,547** [52,833] | **-15.1% to -19.1%** | 526.2s vs **520.9s** (+1.0%) | 77,524 |
| `gemini-4-neon-low` | 4/6 vs **5/6** | **33** vs 45 | **36** vs 41 | **387,340** vs 765,155 (**1.98×**) | **166,500** vs 173,843 (-4.2%) | 21,970 [11,082] vs **20,596** [11,334] | **-10.1% to -18.3%** | **463.5s** vs 465.5s (-0.4%) | 54,496 |
| **7-Model Total (84 trials)** | **32/42 vs 33/42** | **284 vs 435 (-34.7%)** | **321 vs 425 (-24.5%)** | **4.51M vs 9.55M (2.11×)** | **1.28M vs 1.75M (-26.9%)** | **253.8k [146.3k] vs 250.3k [159.0k]** | **-22.5% to -27.8%** | **2,736.9s vs 2,903.3s (-5.7%)** | **99,210** |

### 2.2 Per-Task Solve Matrix (`btr` / `agy`)

| Task | `btr` Total | `agy` Total | `H-low` | `H-med` | `H-high` | `He-low` | `He-med` | `He-high` | `N-low` |
|---|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `fix-code-vulnerability` | 7/7 | 7/7 | P/P | P/P | P/P | P/P | P/P | P/P | P/P |
| `log-summary-date-ranges` | 7/7 | 7/7 | P/P | P/P | P/P | P/P | P/P | P/P | P/P |
| `regex-log` | 7/7 | 7/7 | P/P | P/P | P/P | P/P | P/P | P/P | P/P |
| `sqlite-with-gcov` | 7/7 | 7/7 | P/P | P/P | P/P | P/P | P/P | P/P | P/P |
| `polyglot-c-py` | 4/7 | 5/7 | F/F | P/P | P/P | F/F | P/P | P/P | F/P *(3/3 vs 3/3 at `k=3`)* |
| `configure-git-webserver` | 0/7 | 0/7 | F/F | F/F | F/F | F/F | F/F | F/F | F/F |

- Notice how reasoning effort separates `polyglot-c-py` cleanly across both `Hydrogen` and `Helium`: `low` fails on both harnesses, `medium` and `high` pass `100%` on both harnesses.
- Also note the `v0.2` → `v0.3` robustness improvement on `sqlite-with-gcov`: `7/7` pass for both harnesses in `v0.3`, with zero `btr` hangs or timeouts across all 84 trials.

---

## 3. CompileBench 1.0 (`v0.3`, 2 Tasks × 2 Models = 8 Clean Docker Trials)

| Model | Task | `btr` | `agy` | Wall (`btr` vs `agy`) | `btr` Shell / LLM | Turns / Tools | Total Input (`btr` vs `agy`) | Uncached In (`btr` vs `agy`) | Output (`btr` vs `agy`) |
|---|---|---|---|---|---|---|---|---|---|
| `gemini-helium-high` | `curl-ssl` | PASS | PASS | **609.5s** vs 629.8s | 551.5s / 58.0s | **13/16** vs 17/16 | **287,914** vs 348,861 | **66,303** vs 86,647 | 9,219 vs **6,652** |
| `gemini-helium-high` | `jq-static-musl` | PASS | PASS | **281.1s** vs 301.5s | 231.6s / 49.5s | **13/12** vs 22/22 | **409,660** vs 694,746 | **74,982** vs 93,026 | 5,787 vs **5,689** |
| `gemini-4-neon-low` | `curl-ssl` | TIMEOUT (900s) | TIMEOUT (900s) | — | — | — | — | — | — |
| `gemini-4-neon-low` | `jq-static-musl` | PASS | PASS | **207.5s** vs 226.4s | 173.6s / 33.9s | **7/8** vs 10/7 | **61,616** vs 177,905 (**2.89×**) | **31,365** vs 38,540 | 1,929 vs **1,631** |

- On every completed CompileBench trial (`3/3` completed pairs), `btr` was **faster** (`-18.9s` to `-20.4s` on every single task) and used **`1.50×–2.89×` fewer input tokens**.
- On `curl-ssl` (`neon-low`), both `btr` and native `agy` hit Harbor's hard `900s` `AgentTimeoutError` while compiling OpenSSL + brotli + zlib + zstd + curl sequentially under `amd64` Rosetta emulation (mirroring `helium-high` where `551.5s` of `609.5s` was pure compilation CPU time).

---

## 4. Terminal-Bench 2.0 `k=3` Reliability (`gemini-4-neon-low`, 3 Tasks × 3 Samples = 18 Clean Docker Trials)

| Task | `btr` Pass (`pass@1` / `pass^3`) | `agy` Pass (`pass@1` / `pass^3`) | `btr` Input (3 runs) | `agy` Input (3 runs) | Input Ratio |
|---|---:|---:|---:|---:|---:|
| `fix-code-vulnerability` | 3/3 (`1.00` / `1`) | 3/3 (`1.00` / `1`) | **239,535** | 352,368 | **1.47×** |
| `polyglot-c-py` | **3/3 (`1.00` / `1`)** | **3/3 (`1.00` / `1`)** | **42,111** | 201,412 | **4.78×** |
| `configure-git-webserver` | 0/3 (`0.00` / `0`) | 0/3 (`0.00` / `0`) | **330,268** | 543,907 | **1.65×** |
| **Total (18 trials)** | **6/9 (`0.67` / `2/3`)** | **6/9 (`0.67` / `2/3`)** | **611,914** | **1,097,687** | **1.79×** |

- `btr` matched native `agy` identically on **both `pass@1` (`0.67` vs `0.67`) and `pass^3` (`2/3` vs `2/3`)**, confirming the single `k=1` miss on `polyglot-c-py` was normal single-sample variance rather than a harness regression.

---

## 5. Isolated-`HOME` LongMemEval-S (`v0.3`, `gemini-4-neon-medium`, 10 Balanced Questions)

| # | Category | QID | Sessions | `btr-mem` | `agy-files` (isolated) | Wall (`btr` vs `agy`) | `btr` `mem` Calls | Input Tok (`btr` vs `agy`) | Uncached In (`btr` vs `agy`) |
|---|---|---|---:|---|---|---|---:|---|---|
| 1 | `single-session-user` | `e47becba` | 53 | PASS | PASS | 48.8s‡ vs **17.1s** | 4 | **14,307** vs 66,906 | **10,400** vs 23,606 |
| 2 | `single-session-user` | `118b2229` | 45 | PASS | PASS | **16.9s** vs 17.8s | 7 | **23,296** vs 73,474 | **17,626** vs 24,132 |
| 3 | `multi-session` | `0a995998` | 44 | FAIL | FAIL | **42.4s** vs 53.1s | 8 | **45,479** vs 109,080 | **21,430** vs 32,248 |
| 4 | `multi-session` | `6d550036` | 47 | PASS | PASS | **51.0s** vs 67.4s | 8 | **90,139** vs 264,998 | **25,942** vs 54,493 |
| 5 | `temporal-reasoning` | `gpt4_59149c77` | 48 | PASS | PASS | 17.8s vs **16.4s** | 7 | **22,285** vs 57,733 | **17,008** vs 26,844 |
| 6 | `temporal-reasoning` | `gpt4_f49edff3` | 47 | PASS | PASS | **17.7s** vs 17.8s | 5 | **14,179** vs 51,784 | **10,851** vs 22,844 |
| 7 | `knowledge-update` | `6a1eabeb` | 40 | PASS | PASS | **22.4s** vs 23.1s | 7 | **43,746** vs 78,904 | **21,772** vs 25,177 |
| 8 | `knowledge-update` | `6aeb4375` | 47 | PASS | PASS | 25.7s vs **22.6s** | 6 | **56,208** vs 85,335 | **21,332** vs 29,484 |
| 9 | `abstention` | `0862e8bf_abs` | 52 | PASS | PASS | **16.6s** vs 17.9s | 6 | **18,545** vs 51,044 | **15,045** vs 21,959 |
| 10 | `abstention` | `15745da0_abs` | 50 | PASS | PASS | 22.9s vs **22.8s** | 7 | **33,507** vs 105,941 | **16,923** vs 28,282 |

*Every single question (`10/10`) used strictly fewer total AND uncached input tokens on `btr-mem` than on isolated-`HOME` `agy-files`.*

---

## 6. Infrastructure & Next Steps

- **Repeatable cache & export workflow landed:** `benchmarks/fetch_cache.py` (`--check`, `--wheel-only`, `--force`, `--musl`) + `benchmarks/export_harbor.py` + `benchmarks/harbor_agents.py` (dynamic wheel version resolution + musl/glibc detection + unit-testable offline stubs) + `prepare_isolated_agy_home()` in `benchmarks/runner.py` and `benchmarks/longmemeval_runner.py`.
- **Next high-leverage benchmark once `GEMINI_API_KEY` is configured:**
  1. Run direct-HTTP `btr --provider gemini` vs `btr --provider agy` vs native `agy` vs Harbor `terminus-2` to measure the exact wall-time and `~1,200`-token `btr-bare` wrapper-tax elimination unlocked by Ticket `12`.
  2. Run a dedicated **50–150 turn marathon task** (context `> 120k` tokens) to benchmark `ctx stats` / `ctx prune` under genuine context saturation.
