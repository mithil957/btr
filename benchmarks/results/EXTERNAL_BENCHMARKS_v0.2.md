# `btr v0.2` External Benchmark Study (`btr` vs Native Linux `agy`)

**Date:** `2026-12-18` – `2026-12-19`  
**Branch:** `benchmarks`  
**Host:** macOS `26.6.2` (`arm64`, 12-core Apple Silicon, 16 GB RAM), Colima (`4 CPU / 8 GB RAM / vz + Rosetta`), `harbor 0.30.0`  
**Harnesses compared (same `agy 1.6.1` binary and same model):**
- **`btr-linux-agy` (`btr 0.2.0`):** ~200-word prompt, 1 shell tool (`bash -c` with `stdin=DEVNULL`, spill-to-disk truncation), editable `transcript.json`, SQLite + FTS5 `mem`, packaged `toolbox`. Installed cleanly inside each Harbor container via cached static `uv` + isolated Python `3.13` (`/tmp/btr-bench/venv`) + cached Linux `agy 1.6.1`.
- **`agy-native-linux` (native `agy 1.6.1`):** Stock Antigravity CLI (~12.5k-token built-in system prompt + ~18 built-in tool schemas + built-in skills) using the exact same cached Linux `agy 1.6.1` binary and OAuth credentials.

> **Methodology & Accounting Notes (v2 cleanup):**
> 1. **Clean Docker containers vs host-run memory benchmarks are reported separately.** The 3 Harbor suites (TB-2.0, CompileBench, TB-Pro) ran inside fresh Linux Docker containers with **zero** user MCPs, skills, or plugins. LongMemEval-S ran on the macOS host where stock `agy` had the user's 4 plugins/MCPs/skills loaded (`+1,942` tok/turn) and also compared SQLite FTS5 (`btr-mem`) against 50 flat `.txt` files (`agy-files`).
> 2. **No `output + thinking` double-counting.** Controlled 1-turn `"OK"` probes (`out=19, think=17` and `out=23, think=21`) confirmed that `agy`'s `output_tokens` **already includes** `thinking_tokens`. All tables below report `output_tokens` directly with `thinking_tokens` shown parenthetically as a subset.
> 3. **Estimated API dollar cost is reported alongside raw tokens.** Because ~91% of saved input tokens on clean containers are cached prefix reads (typically priced at 10%–25% of uncached input) while output tokens are flat and cost 5×–8× uncached input, raw input-token ratios (`2.28×`) overstate actual dollar savings (~26%–38% cheaper depending on model pricing weights).

**Saved raw data (`benchmarks/results/external/`):**
- [tb2_hydrogen_5task.jsonl](external/tb2_hydrogen_5task.jsonl) — Terminal-Bench 2.0 (5 tasks, `gemini-4-hydrogen-low`, 10 clean Docker trials)
- [tb2_neon_5task.jsonl](external/tb2_neon_5task.jsonl) — Terminal-Bench 2.0 (5 tasks, `gemini-4-neon-medium`, 10 clean Docker trials)
- [compilebench_neon_3task.jsonl](external/compilebench_neon_3task.jsonl) — CompileBench 1.0 (3 tasks, `gemini-4-neon-medium`, 6 clean Docker trials)
- [tbpro_neon_4hard.jsonl](external/tbpro_neon_4hard.jsonl) — Terminal-Bench Pro 1.0 (4 Hard tasks, `gemini-4-neon-medium`, 8 clean Docker trials)
- [longmemeval_neon_10q.jsonl](external/longmemeval_neon_10q.jsonl) — LongMemEval-S (10 balanced questions across 5 memory categories, `gemini-4-neon-medium`, 20 host trials)

**Runners:** [benchmarks/harbor_agents.py](../harbor_agents.py), [benchmarks/longmemeval_runner.py](../longmemeval_runner.py)

---

## 1. Executive Summary (54 Total External Trials, 0 `btr` Harness Crashes)

### 1A. Clean Docker Containers (`gemini-4-neon-medium`, 12 Tasks / 24 Trials — Zero User MCPs/Skills/Plugins)

Strictly controlled container runs: both harnesses ran inside identical Harbor Docker containers with only the Linux `agy 1.6.1` binary, OAuth token, and CA bundle uploaded.

| Benchmark (Clean Docker) | Solve (`btr` vs `agy`) | Turns (`btr` vs `agy`) | Tools (`btr` vs `agy`) | Total Input (`btr` vs `agy`) | Uncached Input (`btr` vs `agy`) | Output [incl. Think] (`btr` vs `agy`) | Est. Cost Delta* | Wall Time (`btr` vs `agy`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Terminal-Bench 2.0** (5 tasks) | 4/5 vs 4/5 (80%) | **57** vs 88 | **83** vs 119 | **1,216,323** vs 2,606,027 (**2.14×**) | **222,257** vs 299,077 (-25.7%) | **33,664** [19,082] vs 35,379 [19,634] | **-29.4% to -36.1%** | **751.3s** vs 813.9s (-7.7%) |
| **CompileBench 1.0** (3 tasks) | 3/3 vs 3/3 (100%) | **36** vs 55 | **45** vs 59 | **421,551** vs 1,257,491 (**2.98×**) | **146,860** vs 236,545 (-37.9%) | **12,495** [5,034] vs 15,698 [6,170] | **-42.4% to -48.9%** | 1,541.7s vs **1,421.6s** (+8.4%) |
| **Terminal-Bench Pro** (4 Hard) | 2/4 vs 2/4 (50%) | **32** vs 37 | **34** vs 42 | **391,127** vs 758,409 (**1.94×**) | **138,712** vs 200,097 (-30.7%) | 50,193 [25,926] vs **48,698** [24,769] | **-15.1% to -17.3%** | 449.4s vs **417.5s** (+7.6%) |
| **CLEAN DOCKER TOTAL (12 tasks / 24 trials)** | **9/12 vs 9/12 (75.0%)** | **125 vs 180 (-30.6%)** | **162 vs 220 (-26.4%)** | **2.03M vs 4.62M (2.28× fewer)** | **508k vs 736k (-31.0%)** | **96.4k [50.0k] vs 99.8k [50.6k] (-3.4%)** | **-28.1% to -33.8% (1.39×–1.51×)** | **2,742.4s vs 2,653.0s (+3.4%)** |

*\*Estimated API dollar-cost range computed in normalized uncached-input units (`uncached_in + cached_in * w_cache + output * w_out`), spanning `w_cache = 0.10, w_out = 6.0` (left) to `w_cache = 0.25, w_out = 8.0` (right). Across broader typical pricing weights (`0.10×–0.25×` cache, `5×–8×` output), clean-container savings span **-25.6% (`1.34×`) to -37.9% (`1.61×`)**.*

*(Additional clean-container `gemini-4-hydrogen-low` Terminal-Bench 2.0 run, 5 tasks / 10 trials: `btr` **2/5 (40%)** vs `agy` **2/5 (40%)**, turns **39** vs **44**, tools **49** vs **53**, input **435,738** [`148,603` unc] vs **829,074** [`169,479` unc] [`1.90×` fewer], output **11,397** [`4,453` think] vs **11,090** [`4,535` think], est. cost **-18.6% to -26.4%**, wall **387.5s** vs **808.7s** [`2.1×` faster because `agy` hung 8m37s in `apt-get`].)*

### 1B. Host-Run LongMemEval-S (`gemini-4-neon-medium`, 10 Questions / 20 Trials — Reported Separately)

This end-to-end memory product benchmark tests `btr + mem` (pre-indexed SQLite + FTS5) against stock `agy` searching 50 flat `.txt` session transcripts (~470 sessions / ~1.15M tokens total across 10 questions).

> **Host-run caveat:** Unlike the Harbor Docker suites, LongMemEval-S ran on the macOS host where stock `agy` loaded the user's 4 enabled plugins/MCPs/skills, adding `~1,942` tokens/turn (`~95k` tokens across 49 turns, mostly cached). It also compares different retrieval backends (SQLite FTS5 vs flat files), so it is kept separate from the container totals above.

| Benchmark (macOS Host) | Solve (`btr-mem` vs `agy-files`) | Turns | Tools (`btr` = 100% `mem`) | Total Input | Uncached Input | Output [incl. Think] | Est. Cost Delta* | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LongMemEval-S** (10q, 5 categories) | **9/10 vs 9/10 (90.0%)** | **37** vs 49 (-24.5%) | 64 vs **51** | **300,551** vs 1,048,054 (**3.49×** raw; ~**3.17×** adj.†) | **162,489** vs 295,459 (**-45.0%**) | **13,260** [8,501] vs 19,998 [12,570] (**-33.7%**) | **-47.9% to -52.9%** (`1.92×–2.12×`) | **262.8s** vs 311.0s (**-15.5%**) |

*†Subtracting the ~95k host-plugin prompt overhead (`49 turns × ~1,942 tok`) leaves ~953k clean-stock input tokens (`~3.17×` vs `btr-mem`).*

### 1C. Prompt-Overhead Decomposition & Equal-Turn Control

Why did `btr` consume fewer tokens on clean Docker containers, and how much came from prompt size vs fewer turns? Two controlled measurements isolate the mechanisms:

#### Controlled 1-Turn Prompt-Overhead Probe (`"Reply with only the single word OK..."`, `gemini-4-hydrogen-low`)

| Mode | Turn-1 Input Tokens | Overhead vs `btr` | Output (`think`) | What's Loaded |
|---|---:|---:|---:|---|
| **Host `agy`** (user `~/.gemini`) | 14,458 | +12,917 (9.4×) | 19 (17) | Stock `agy 1.6.1` + 4 plugins (4 lazy MCP servers, 4 skills) + `impeccable` + 7 `~/.agents/skills` |
| **Clean `agy`** (isolated `HOME`, `--no-server`) | 12,516 | +10,975 (8.1×) | 23 (21) | Stock `agy 1.6.1` built-in system prompt + ~18 built-in tool schemas + built-in skills |
| **`btr`** (`agy --agent btr-bare`) | **1,541** | baseline (1.0×) | 67 (45) | `excludeDefaultComponents: true` + `tools: [finish]` + `--json-schema` + ~200-word `prompt.md` |

- **~85% of host `agy`'s per-turn prompt bloat (`+10,975` tok) is stock `agy` itself**, not user MCPs/skills (`+1,942` tok, because `agy` lazy-loads MCP schemas).
- **Zero user MCP contamination in Harbor containers:** All 3 Docker suites ran at the clean `12,516` vs `1,541` baseline.

#### Equal-Turn Natural Experiment (`python-prime-http-server`, TB-Pro, Clean Docker — Both 8 Turns / 7 Tool Calls)

| Harness | Turns / Tools | Total Input | Uncached Input | Cached Input | Output [Think] | Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| **`btr-linux-agy`** | 8 / 7 | **104,509** | 39,627 (+1.6%) | **64,882** | 18,176 [9,116] (+1.5%) | 136.8s (+13.9%) |
| **`agy-native-linux`** | 8 / 7 | 161,222 | **39,013** | 122,209 | **17,905** [9,126] | **120.0s** |

When turn counts tie on a clean container, `btr` saves ~7k **cached** tokens/turn from its smaller system prompt, uses slightly *more* uncached input (+1.6%) and output (+1.5%) (escaping Python source inside bash heredocs), and runs 14% slower. Across the full 12-task clean Docker set, **the real dollar savings (~28%–34%) come from two mechanisms working together**:
1. **30.6% fewer LLM round trips** (`125` vs `180` turns) via shell command batching (and skipping `update_steps` / single-purpose tool chatter), which cuts uncached input by **31.0%** (`508k` vs `736k`).
2. **Eliminating stock `agy`'s ~11k-token built-in prefix**, which cuts cached prefix reads by `2.37M` tokens (**91.2%** of the `2.59M` total input reduction).

### Headline Conclusions
1. **Zero capability loss from Bitter-Lesson minimalism:** On `gemini-4-neon-medium`, `btr` matched native `agy` on **every single task** — `9/12` vs `9/12` in clean Docker containers and `9/10` vs `9/10` on LongMemEval-S — hitting the exact same pass/fail boundaries on `terminal-bench-pro` and `configure-git-webserver`.
2. **Real, verified ~28%–34% API cost savings on clean containers (not 2.3×–6×):** Total input dropped **2.28×** (`2.03M` vs `4.62M`), uncached input dropped **31.0%** (`508k` vs `736k`), and output tokens were essentially flat (**-3.4%**, `96.4k` vs `99.8k`). Accounting for cached-read discounts and higher output prices yields **~28%–34% (`1.39×–1.51×`) real cost reduction** on clean coding containers.
3. **SQLite FTS5 `mem` is a genuine force multiplier on LongMemEval-S:** Across ~470 past sessions (~1.15M tokens), `btr-mem` made **64 `mem` calls (100% of its tool calls)**, matched `9/10` accuracy, ran **15.5% faster**, cut uncached input by **45.0%**, cut output tokens by **33.7%**, and cut estimated cost by **~48%–53%** — *even before compact `mem query` JSON formatting*.
4. **`transcript.json` editing contributed 0% of the measured gains:** Across all 54 external trials, `transcript_edits == 0`. Peak single-turn context stayed between `23k` and `40k` tokens with `65%–89%` prefix caching, where editing the transcript breaks cache for no benefit. Evaluating self-editable transcripts (`ctx stats` / `ctx prune`) requires a dedicated **50–100+ turn** long-horizon benchmark where context exceeds `80k–150k` tokens.

---

## 2. Wall-Time & Speed Deep Dive

| Speed Metric | Clean Docker (12 Neon Tasks) | Host LongMemEval-S (10 Neon Qs) | Takeaway |
|---|---:|---:|---|
| **Tasks where `btr` finished faster** | **7 / 12 (58.3%)** | **7 / 10 (70.0%)** | `btr` is faster on most individual tasks in both groups |
| **Median task wall time (`btr` vs `agy`)** | **146.7s** vs 155.4s | **20.7s** vs 22.7s | Typical task is ~2–9s faster on `btr` |
| **Median per-task delta** | **-3.6%** | **-10.0%** | Consistent modest speedup on typical tasks |
| **Total wall time (`btr` vs `agy`)** | 2,742.4s vs **2,653.0s** (+3.4%) | **262.8s** vs 311.0s (**-15.5%**) | Clean Docker total swung by 1 Rosetta build outlier |
| **Clean Docker excl. `coreutils-old-version` (11 tasks)** | **2,054.3s** vs 2,126.8s (**-3.4%**) | — | Without the single Rosetta build outlier, `btr` is faster |

### Why Wall Time Is Close Despite 31% Fewer Turns and 2.28× Fewer Input Tokens
1. **Single Rosetta compilation outlier (`coreutils-old-version`):** `btr` spent **575.2s of its 688.1s** purely inside `make` compiling 2003 GNU coreutils under `amd64` Rosetta (`112.9s` LLM wait across 22 turns). Native `agy` ran `make -k -j$(nproc)` upfront to gather all errors in one pass (`526.2s` total), swinging the 12-task clean-container sum by `+161.9s`. On the other two CompileBench tasks (`curl-ssl`, `jq-static-musl`), `btr` was **~20s faster on each**.
2. **Where `btr` is meaningfully faster:**
   - **Memory / multi-turn lookup (`LongMemEval-S`):** **-15.5% faster** (`262.8s` vs `311.0s`, faster on 7/10 questions) — FTS5 + SQL hits answers in 1–2 fewer round trips than grepping 50 text files.
   - **Shell-heavy sysadmin/debugging (`TB-2.0` Neon):** **-7.7% faster** (`751.3s` vs `813.9s`, faster on 4/5 tasks) — command batching collapses 2–3 separate tool calls into 1 shell turn.
   - **Hang resilience (`TB-2.0` Hydrogen):** **-52.1% faster (2.1× faster)** (`387.5s` vs `808.7s`) — `btr`'s `stdin=DEVNULL` + per-command timeout prevented native `agy`'s 8m37s `apt-get` background hang on `sqlite-with-gcov`.
3. **Why `btr` isn't faster on heavy code-generation tasks (`TB-Pro` +7.6% slower):**
   - **Piggybacking on `agy` CLI:** `btr` still routes every model turn through `agy`'s Go daemon + `stream-json` IPC + `transcript.jsonl` tailing, so it pays `agy`'s CLI overhead *plus* a wrapper tax instead of calling a direct HTTP model API.
   - **Output-token dominance on large file generation:** On `python-prime-http-server` (`136.8s` vs `120.0s`, both 8 turns) and `implement-depgraph-dependency-resolver` (`156.5s` vs `145.4s`, both 9 turns), `btr` spent only `0.4s–1.0s` in shell execution; the `11s–17s` difference came from decoding ~18k–20k output tokens (including JSON-escaping full Python files inside bash heredocs vs `agy`'s native `write_file`).

---

## 3. Per-Suite Breakdown Tables

### 3.1 Terminal-Bench 2.0 (`gemini-4-neon-medium`, 5 Tasks — Clean Docker)

| Task (Difficulty) | `btr` | `agy` | Wall (`btr` vs `agy`) | Turns / Tools | Input Tok (`btr` vs `agy`) | Uncached In (`btr` vs `agy`) | Output [Think] (`btr` vs `agy`) |
|---|---|---|---|---|---|---|---|
| `build-cython-ext` (medium) | PASS | PASS | 296.1s vs **293.2s** | **25/36** vs 33/57 | **648,660** vs 1,478,086 | **70,269** vs 106,899 | **11,689** [4,666] vs 12,552 [4,769] |
| `fix-code-vulnerability` (hard) | PASS | PASS | **67.6s** vs 81.9s | **8/16** vs 15/17 | **133,401** vs 328,836 | 52,657 vs **52,103** | **4,159** [2,568] vs 4,248 [2,888] |
| `polyglot-c-py` (medium) | PASS | PASS | **70.1s** vs 82.7s | **5/4** vs 8/7 | **26,118** vs 133,907 | **14,275** vs 31,206 | **7,046** [5,095] vs 8,204 [6,183] |
| `sqlite-with-gcov` (medium) | PASS | PASS | **182.9s** vs 190.7s | **12/17** vs 17/17 | **290,415** vs 331,914 | **50,997** vs 55,297 | 3,802 [2,018] vs **3,588** [1,741] |
| `configure-git-webserver` (hard) | FAIL | FAIL | **134.4s** vs 165.5s | **7/10** vs 15/21 | **117,729** vs 333,284 | **34,059** vs 53,572 | 6,968 [4,735] vs **6,787** [4,053] |

### 3.2 Terminal-Bench 2.0 (`gemini-4-hydrogen-low`, 5 Tasks — Clean Docker)

| Task (Difficulty) | `btr` | `agy` | Wall (`btr` vs `agy`) | Turns / Tools | Input Tok (`btr` vs `agy`) | Notes |
|---|---|---|---|---|---|---|
| `fix-code-vulnerability` (hard) | PASS | PASS | 30.2s vs **26.3s** | 8/12 vs 8/13 | **130,241** vs 145,036 | Both clean |
| `sqlite-with-gcov` (medium) | **PASS** | FAIL | **94.7s** vs 540.5s | 8/11 vs 5/4 | 101,120 vs 65,840 *(aborted)* | `agy` hung 8m37s in `apt-get` |
| `configure-git-webserver` (hard) | FAIL | **PASS** | 51.9s vs **46.5s** | 6/5 vs 11/16 | **41,933** vs 179,226 | `btr` skipped `openssh-server` |
| `build-cython-ext` (medium) | FAIL *(10/11)* | FAIL *(10/11)* | 193.1s vs **184.4s** | **13/18** vs 17/18 | **152,893** vs 400,929 | `btr` passed 11/11 in smoke run |
| `polyglot-c-py` (medium) | FAIL | FAIL | 17.6s vs **11.0s** | 4/3 vs 3/2 | **9,551** vs 38,043 | Both forgot `rm /app/polyglot/cmain` |

### 3.3 CompileBench 1.0 (`gemini-4-neon-medium`, 3 Tasks — Clean Docker)

| Task (Difficulty) | `btr` | `agy` | Wall (`btr` vs `agy`) | `btr` Shell / LLM | Turns / Tools | Input Tok (`btr` vs `agy`) | Output [Think] (`btr` vs `agy`) |
|---|---|---|---|---|---|---|---|
| `coreutils-old-version` (med, 2003 v5.0) | PASS | PASS | 688.1s vs **526.2s** | 575.2s / 112.9s | **22/21** vs 27/32 | **257,915** vs 716,445 | **5,295** [2,344] vs 6,781 [2,678] |
| `curl-ssl` (med, TLS 1.2/1.3 + brotli/zlib/zstd) | PASS | PASS | **637.6s** vs 658.0s | 578.3s / 59.3s | **7/10** vs 17/15 | **92,822** vs 335,625 | **4,485** [1,559] vs 5,503 [2,154] |
| `jq-static-musl` (hard, static musl) | PASS | PASS | **216.0s** vs 237.4s | 171.0s / 45.0s | **7/14** vs 11/12 | **70,814** vs 205,421 | **2,715** [1,131] vs 3,414 [1,338] |

### 3.4 Terminal-Bench Pro 1.0 (`gemini-4-neon-medium`, 4 Hard Tasks — Clean Docker)

| Task (Hard) | `btr` | `agy` | Wall (`btr` vs `agy`) | Turns / Tools | Input Tok (`btr` vs `agy`) | Uncached In (`btr` vs `agy`) | Output [Think] (`btr` vs `agy`) |
|---|---|---|---|---|---|---|---|
| `debug-bst-segfault-with-gdb` | PASS | PASS | **67.3s** vs 75.1s | **8/8** vs 10/11 | **59,749** vs 179,070 | **23,337** vs 35,114 | 7,125 [4,159] vs **6,783** [3,610] |
| `implement-depgraph-dependency-resolver` | PASS | PASS | 156.5s vs **145.4s** | **9/8** vs 9/11 | **128,536** vs 192,529 | **48,837** vs 82,870 | 19,716 [9,468] vs **17,762** [8,390] |
| `python-prime-http-server` | FAIL | FAIL | 136.8s vs **120.0s** | 8/7 vs 8/7 | **104,509** vs 161,222 | 39,627 vs **39,013** | 18,176 [9,116] vs **17,905** [9,126] |
| `recover-and-sanitize-git-db-credential` | FAIL | FAIL | 88.7s vs **77.0s** | **7/11** vs 10/13 | **98,333** vs 225,588 | **26,911** vs 43,100 | **5,176** [3,183] vs 6,248 [3,643] |

### 3.5 LongMemEval-S (`gemini-4-neon-medium`, 10 Balanced Questions — macOS Host)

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
2. **Highest-leverage follow-ups:**
   - **Isolate `HOME` on host baselines (`runner.py` and `longmemeval_runner.py`):** Pass an isolated `HOME` (zero user plugins/MCPs/skills) + `--no-server` whenever running host `agy` baselines so future LongMemEval-S and local runs have zero plugin contamination.
   - **Re-run LongMemEval-S after compact `mem query` (Bucket 1):** `mem query` currently pretty-prints JSON (`indent=2`); switching to compact JSON/TSV should drop `btr-mem`'s LongMemEval token cost another ~30–40%.
   - **Direct HTTP API provider speed test:** Removing `agy` CLI IPC overhead by calling Gemini/OpenAI/Anthropic APIs directly should eliminate the `btr-bare` ~1.2k-token wrapper tax, unlock real wall-time speedups on code-generation tasks, and enable head-to-head comparison against Harbor's `terminus-2` and `mini-swe-agent`.
   - **True long-horizon (50–100+ turn) context-compaction benchmark:** Because `transcript_edits == 0` on all 54 short-horizon trials, evaluating `ctx stats` / `ctx prune` requires multi-stage tasks where working context genuinely exceeds `80k–150k` tokens.
   - **Multi-trial reliability (`k = 3`, `pass^3`):** Expand sample size on Terminal-Bench Pro and LongMemEval-S (e.g., 50 questions) to narrow variance bars.
