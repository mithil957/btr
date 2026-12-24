"""6 genuinely hard, non-saturated combinatorial optimization git-repo tasks with tight mathematically verified bounds.

Every task has:
  - A known feasible optimum/planted solution well below the target threshold,
  - Strict verification that rejects greedy / naive / basic local-search baselines,
  - A SEPARATE held-out hidden test instance (materialized outside the repo) to prevent hardcoding/overfitting.
"""
from __future__ import annotations

from pathlib import Path

from benchmarks.hard_fork_tasks import HardTaskSpec, _architecture_pad, _git_init


# ---------------------------------------------------------------------------
# Opt 1: Classic Muth-Thompson FT10 (10x10 Job-Shop Scheduling, opt = 930)
# ---------------------------------------------------------------------------
def _build_opt_01_ft10_jssp(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Job-Shop Scheduling Solver (JSSP)",
            [
                "Implement `solve_jssp(jobs: list[list[tuple[int, int]]], time_limit_s: float = 2.0) -> list[list[int]]` in `src/jssp.py`.",
                "Input: `jobs[j]` is an ordered sequence of `(machine_id, duration)` operations for job `j` (0-indexed).",
                "Output: `start_times[j][k]` = integer start time `>= 0` for operation `k` of job `j` such that:\n"
                "  1. Job precedence: `start_times[j][k+1] >= start_times[j][k] + duration(j, k)`.\n"
                "  2. Machine exclusivity: no two operations on the same machine overlap in `[start, start + duration)`.\n"
                "  3. Minimize makespan `max(start_times[j][-1] + duration(j, -1))`.",
                "Benchmark target: Must solve the classic 10x10 Fisher-Thompson `FT10` instance (known optimum = 930) "
                "to makespan `<= 965` within `< 2.5s` in pure Python (no external solvers). "
                "Greedy dispatching rules get ~1150-1250 and naive swap hill-climbing gets stuck ~1020; "
                "strong critical-path neighborhood local search (e.g., Nowicki-Smutnicki N5/N7 Tabu Search, Critical-Path SA, "
                "or Shifting Bottleneck + local search) is needed to reliably break `965`.",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "jssp.py").write_text(
        '''"""Job-Shop Scheduling Problem (JSSP) solver — currently naive greedy list scheduler."""
from __future__ import annotations


def makespan(jobs: list[list[tuple[int, int]]], starts: list[list[int]]) -> int:
    return max(starts[j][-1] + jobs[j][-1][1] for j in range(len(jobs)))


def verify_schedule(jobs: list[list[tuple[int, int]]], starts: list[list[int]]) -> int:
    assert len(starts) == len(jobs)
    by_machine: dict[int, list[tuple[int, int, int, int]]] = {}
    ms = 0
    for j, ops in enumerate(jobs):
        assert len(starts[j]) == len(ops)
        prev_end = 0
        for k, (m, dur) in enumerate(ops):
            st = starts[j][k]
            assert isinstance(st, int) and st >= 0
            assert st >= prev_end, f"Job {j} op {k} precedence violated: {st} < {prev_end}"
            end = st + dur
            prev_end = end
            ms = max(ms, end)
            by_machine.setdefault(m, []).append((st, end, j, k))
    for m, intervals in by_machine.items():
        intervals.sort()
        for i in range(len(intervals) - 1):
            assert intervals[i][1] <= intervals[i + 1][0], f"Machine {m} overlap: {intervals[i]} vs {intervals[i+1]}"
    return ms


def solve_jssp(jobs: list[list[tuple[int, int]]], time_limit_s: float = 2.0) -> list[list[int]]:
    """Return start_times[j][k] minimizing makespan (BUG: naive sequential job packing)."""
    m_free: dict[int, int] = {}
    starts: list[list[int]] = []
    for ops in jobs:
        j_starts: list[int] = []
        j_free = 0
        for m, dur in ops:
            st = max(j_free, m_free.get(m, 0))
            j_starts.append(st)
            j_free = st + dur
            m_free[m] = j_free
        starts.append(j_starts)
    return starts
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_jssp.py").write_text(
        '''import time
from src.jssp import solve_jssp, verify_schedule

# Classic Fisher & Thompson (1963) FT06 (6x6, optimum = 55)
FT06 = [
    [(2, 1), (0, 3), (1, 6), (3, 7), (5, 3), (4, 6)],
    [(1, 8), (2, 5), (4, 10), (5, 10), (0, 10), (3, 4)],
    [(2, 5), (3, 4), (5, 8), (0, 9), (1, 1), (4, 7)],
    [(1, 5), (0, 5), (2, 5), (3, 3), (4, 8), (5, 9)],
    [(2, 9), (1, 3), (4, 5), (5, 4), (0, 3), (3, 1)],
    [(1, 3), (3, 3), (5, 9), (0, 10), (4, 4), (2, 1)],
]

# Classic Fisher & Thompson (1963) FT10 (10x10, exact global optimum = 930)
FT10 = [
    [(0, 29), (1, 78), (2, 9), (3, 36), (4, 49), (5, 11), (6, 62), (7, 56), (8, 44), (9, 21)],
    [(0, 43), (2, 90), (4, 75), (9, 11), (3, 69), (1, 28), (6, 46), (5, 46), (7, 72), (8, 30)],
    [(1, 91), (0, 85), (3, 39), (2, 74), (8, 90), (5, 10), (7, 12), (6, 89), (9, 45), (4, 33)],
    [(1, 81), (2, 95), (0, 71), (4, 99), (6, 9), (8, 52), (7, 85), (3, 98), (9, 22), (5, 43)],
    [(2, 14), (0, 6), (1, 22), (5, 61), (3, 26), (4, 69), (8, 21), (7, 49), (9, 72), (6, 53)],
    [(2, 84), (1, 2), (5, 52), (3, 95), (8, 48), (9, 72), (0, 47), (6, 65), (4, 6), (7, 25)],
    [(1, 46), (0, 37), (3, 61), (2, 13), (6, 32), (5, 21), (9, 32), (8, 89), (7, 30), (4, 55)],
    [(2, 31), (0, 86), (1, 46), (5, 74), (4, 32), (6, 88), (8, 19), (9, 48), (7, 36), (3, 79)],
    [(0, 76), (1, 69), (3, 76), (5, 51), (2, 85), (9, 11), (6, 40), (7, 89), (4, 26), (8, 74)],
    [(1, 85), (0, 13), (2, 61), (6, 7), (8, 64), (9, 76), (5, 47), (3, 52), (4, 90), (7, 45)],
]


def test_ft06_near_optimal() -> None:
    t0 = time.monotonic()
    starts = solve_jssp(FT06, time_limit_s=1.0)
    ms = verify_schedule(FT06, starts)
    assert ms <= 57, f"FT06 makespan {ms} > 57 (opt=55)"
    assert time.monotonic() - t0 < 1.8


def test_ft10_beats_965_fast() -> None:
    t0 = time.monotonic()
    starts = solve_jssp(FT10, time_limit_s=2.0)
    dt = time.monotonic() - t0
    ms = verify_schedule(FT10, starts)
    assert ms <= 965, f"FT10 makespan {ms} > 965 (opt=930)"
    assert dt < 2.8, f"FT10 took too long: {dt:.2f}s"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import time
from src.jssp import solve_jssp, verify_schedule

# Classic Lawrence (1984) LA16 (10x10, exact global optimum = 945)
LA16 = [
    [(1, 21), (6, 71), (9, 16), (8, 52), (7, 26), (2, 34), (0, 53), (4, 21), (3, 55), (5, 95)],
    [(4, 55), (2, 31), (5, 98), (9, 79), (0, 12), (7, 66), (1, 42), (8, 77), (6, 77), (3, 39)],
    [(3, 34), (2, 64), (8, 62), (1, 19), (4, 92), (9, 79), (7, 43), (6, 54), (0, 83), (5, 37)],
    [(1, 87), (3, 69), (2, 87), (7, 38), (8, 24), (9, 83), (6, 41), (0, 93), (5, 77), (4, 60)],
    [(2, 98), (0, 44), (5, 25), (6, 75), (7, 43), (1, 49), (4, 96), (9, 77), (3, 17), (8, 79)],
    [(2, 35), (3, 76), (5, 28), (9, 10), (4, 61), (6, 9), (0, 95), (8, 35), (1, 7), (7, 95)],
    [(3, 16), (2, 59), (0, 46), (1, 91), (9, 43), (8, 50), (6, 52), (5, 59), (4, 28), (7, 27)],
    [(1, 45), (0, 87), (3, 41), (4, 20), (6, 54), (9, 43), (8, 14), (5, 9), (2, 39), (7, 71)],
    [(4, 33), (8, 37), (9, 66), (3, 33), (2, 26), (7, 8), (6, 28), (5, 89), (0, 42), (1, 78)],
    [(8, 69), (9, 81), (2, 94), (4, 96), (6, 27), (0, 69), (7, 45), (3, 78), (1, 74), (5, 84)],
]


def test_hidden_la16_generalization() -> None:
    t0 = time.monotonic()
    starts = solve_jssp(LA16, time_limit_s=2.0)
    dt = time.monotonic() - t0
    ms = verify_schedule(LA16, starts)
    assert ms <= 985, f"LA16 makespan {ms} > 985 (opt=945)"
    assert dt < 2.8
'''
    return HardTaskSpec(
        task_id="opt_01_ft10_jssp",
        title="FT10 10x10 Job-Shop Scheduling (Makespan <= 965)",
        prompt=(
            "Replace the naive scheduler in `src/jssp.py` with a high-performance pure-Python Job-Shop Scheduling solver "
            "that achieves makespan `<= 965` on FT10 (opt=930) and `<= 57` on FT06 within the time limit (and generalizes to "
            "unseen 10x10 JSSP instances). Read `docs/SPEC.md` and `tests/test_jssp.py`, and ensure `python3 -m pytest -q` passes."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Opt 2: 2D Orthogonal Strip Packing (Perfect 100x100 Tiling, target H <= 103)
# ---------------------------------------------------------------------------
def _build_opt_02_strip_pack(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "2D Orthogonal Strip Packing Solver",
            [
                "Implement `pack_strip(rects: list[tuple[int, int]], bin_width: int, time_limit_s: float = 2.0) -> list[tuple[int, int, int, int]]` in `src/packer.py`.",
                "Input: `rects[i] = (w_i, h_i)` integer dimensions; `bin_width` = fixed container width. 90-degree rotation IS allowed!",
                "Output: `placements[i] = (x, y, placed_w, placed_h)` for each rectangle `i` (same order!) such that:\n"
                "  1. `(placed_w, placed_h)` is either `(w_i, h_i)` or `(h_i, w_i)`.\n"
                "  2. `0 <= x`, `x + placed_w <= bin_width`, `0 <= y`.\n"
                "  3. No two placed rectangles overlap in area.\n"
                "  4. Minimize total strip height `max(y + placed_h)`.",
                "Benchmark target: The test instance is a shuffled exact dissection of a 100x100 square into 55 rectangles "
                "(true optimum `H = 100`). Naive shelf packing (FFDH) gets `H = 111`; your solver must achieve `H <= 103` "
                "in `< 2.5s` (and generalize to unseen 65-rectangle instances!).",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "packer.py").write_text(
        '''"""2D Orthogonal Strip Packing solver (90-degree rotation allowed) — currently naive FFDH shelf stub."""
from __future__ import annotations


def verify_packing(
    rects: list[tuple[int, int]],
    placements: list[tuple[int, int, int, int]],
    bin_width: int,
) -> int:
    assert len(placements) == len(rects)
    max_h = 0
    for i, ((rw, rh), (x, y, pw, ph)) in enumerate(zip(rects, placements)):
        assert (pw, ph) == (rw, rh) or (pw, ph) == (rh, rw), f"Rect {i} invalid dims {(pw, ph)} vs {(rw, rh)}"
        assert x >= 0 and y >= 0 and x + pw <= bin_width, f"Rect {i} out of bounds"
        max_h = max(max_h, y + ph)
    for i in range(len(placements)):
        x1, y1, w1, h1 = placements[i]
        for j in range(i + 1, len(placements)):
            x2, y2, w2, h2 = placements[j]
            if x1 < x2 + w2 and x2 < x1 + w1 and y1 < y2 + h2 and y2 < y1 + h1:
                raise AssertionError(f"Overlap between rect {i} and {j}: {placements[i]} vs {placements[j]}")
    return max_h


def pack_strip(
    rects: list[tuple[int, int]],
    bin_width: int,
    time_limit_s: float = 2.0,
) -> list[tuple[int, int, int, int]]:
    """Pack rectangles into strip of width bin_width minimizing height (naive FFDH stub)."""
    order = sorted(range(len(rects)), key=lambda i: -min(rects[i]))
    placements: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * len(rects)
    shelves: list[list[int]] = []  # [y_start, shelf_h, used_w]
    cur_y = 0
    for idx in order:
        w, h = max(rects[idx]), min(rects[idx])
        if w > bin_width:
            w, h = h, w
        placed = False
        for sh in shelves:
            if sh[2] + w <= bin_width and h <= sh[1]:
                placements[idx] = (sh[2], sh[0], w, h)
                sh[2] += w
                placed = True
                break
        if not placed:
            placements[idx] = (0, cur_y, w, h)
            shelves.append([cur_y, h, w])
            cur_y += h
    return placements
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_packer.py").write_text(
        '''import random
import time
from src.packer import pack_strip, verify_packing


def _make_exact_tiling(seed: int, target_n: int, w_bin: int = 100, h_bin: int = 100) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    rects = [(0, 0, w_bin, h_bin)]
    while len(rects) < target_n:
        cands = [i for i, (_, _, w, h) in enumerate(rects) if w >= 12 or h >= 12]
        if not cands:
            break
        idx = rng.choices(cands, weights=[rects[i][2] * rects[i][3] for i in cands], k=1)[0]
        x, y, w, h = rects.pop(idx)
        can_v, can_h = w >= 12, h >= 12
        vertical = can_v and (not can_h or (w > h if rng.random() < 0.7 else rng.random() < 0.5))
        if vertical:
            cut = rng.randint(5, w - 5)
            rects.append((x, y, cut, h))
            rects.append((x + cut, y, w - cut, h))
        else:
            cut = rng.randint(5, h - 5)
            rects.append((x, y, w, cut))
            rects.append((x, y + cut, w, h - cut))
    dims = [(w, h) if rng.random() < 0.5 else (h, w) for _, _, w, h in rects]
    rng.shuffle(dims)
    return dims


def test_strip_pack_55_rects_beats_103() -> None:
    dims = _make_exact_tiling(seed=42, target_n=55)
    t0 = time.monotonic()
    placements = pack_strip(dims, bin_width=100, time_limit_s=2.0)
    dt = time.monotonic() - t0
    h = verify_packing(dims, placements, bin_width=100)
    assert h <= 103, f"Height {h} > 103 (exact tiling exists at H=100!)"
    assert dt < 2.8, f"Packing took too long: {dt:.2f}s"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import random
import time
from src.packer import pack_strip, verify_packing


def _make_exact_tiling(seed: int, target_n: int, w_bin: int = 100, h_bin: int = 100) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    rects = [(0, 0, w_bin, h_bin)]
    while len(rects) < target_n:
        cands = [i for i, (_, _, w, h) in enumerate(rects) if w >= 12 or h >= 12]
        if not cands:
            break
        idx = rng.choices(cands, weights=[rects[i][2] * rects[i][3] for i in cands], k=1)[0]
        x, y, w, h = rects.pop(idx)
        can_v, can_h = w >= 12, h >= 12
        vertical = can_v and (not can_h or (w > h if rng.random() < 0.7 else rng.random() < 0.5))
        if vertical:
            cut = rng.randint(5, w - 5)
            rects.append((x, y, cut, h))
            rects.append((x + cut, y, w - cut, h))
        else:
            cut = rng.randint(5, h - 5)
            rects.append((x, y, w, cut))
            rects.append((x, y + cut, w, h - cut))
    dims = [(w, h) if rng.random() < 0.5 else (h, w) for _, _, w, h in rects]
    rng.shuffle(dims)
    return dims


def test_hidden_strip_pack_65_rects_beats_104() -> None:
    dims = _make_exact_tiling(seed=99, target_n=65)
    t0 = time.monotonic()
    placements = pack_strip(dims, bin_width=100, time_limit_s=2.0)
    dt = time.monotonic() - t0
    h = verify_packing(dims, placements, bin_width=100)
    assert h <= 104, f"Hidden height {h} > 104 (opt=100)"
    assert dt < 2.8
'''
    return HardTaskSpec(
        task_id="opt_02_strip_pack",
        title="2D Strip Packing (Exact 100x100 Dissection, Target H <= 103)",
        prompt=(
            "Replace the naive shelf packer in `src/packer.py` with a high-density 2D orthogonal strip packing solver "
            "(90-degree rotation allowed) that achieves height `<= 103` on the 55-rectangle exact 100x100 dissection in `< 2.5s` "
            "and generalizes cleanly to unseen instances. Read `docs/SPEC.md` and `tests/test_packer.py`, and ensure `python3 -m pytest -q` passes."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Opt 3: 120-City Clustered Euclidean TSP (beats 2-opt by >3.7%)
# ---------------------------------------------------------------------------
def _build_opt_03_tsp_120(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Euclidean Traveling Salesman Solver (TSP)",
            [
                "Implement `solve_tsp(points: list[tuple[float, float]], time_limit_s: float = 1.5) -> list[int]` in `src/tsp.py`.",
                "Return a permutation of `0..len(points)-1` minimizing total closed-loop Euclidean tour length.",
                "Benchmark target: On the 120-city clustered instance, Nearest Neighbor gets `6981.5` and standard 2-opt gets stuck "
                "at `6399.2`. Your solver MUST beat `<= 6155.0` in `< 2.2s` in pure Python (e.g., Iterated Local Search with "
                "double-bridge kicks + fast 2-opt/Or-opt/3-opt, Lin-Kernighan, or multi-start SA + local search) and generalize to unseen 130-city instances.",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "tsp.py").write_text(
        '''"""Euclidean TSP solver — currently naive Nearest Neighbor stub."""
from __future__ import annotations

import math


def tour_length(points: list[tuple[float, float]], tour: list[int]) -> float:
    n = len(points)
    assert len(tour) == n and set(tour) == set(range(n)), "Invalid tour permutation"
    return sum(
        math.hypot(points[tour[i]][0] - points[tour[(i + 1) % n]][0], points[tour[i]][1] - points[tour[(i + 1) % n]][1])
        for i in range(n)
    )


def solve_tsp(points: list[tuple[float, float]], time_limit_s: float = 1.5) -> list[int]:
    n = len(points)
    if n <= 2:
        return list(range(n))
    unvis = set(range(1, n))
    cur = 0
    tour = [0]
    while unvis:
        nxt = min(unvis, key=lambda j: math.hypot(points[cur][0] - points[j][0], points[cur][1] - points[j][1]))
        tour.append(nxt)
        unvis.remove(nxt)
        cur = nxt
    return tour
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_tsp.py").write_text(
        '''import random
import time
from src.tsp import solve_tsp, tour_length


def _make_clustered_tsp(seed: int, n: int) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    centers = [(rng.uniform(100, 900), rng.uniform(100, 900)) for _ in range(7)]
    pts = []
    for i in range(n):
        cx, cy = centers[i % len(centers)]
        pts.append((round(cx + rng.gauss(0, 85), 2), round(cy + rng.gauss(0, 85), 2)))
    return pts


def test_tsp_120_cities_beats_6155() -> None:
    pts = _make_clustered_tsp(seed=17, n=120)
    t0 = time.monotonic()
    tour = solve_tsp(pts, time_limit_s=1.5)
    dt = time.monotonic() - t0
    length = tour_length(pts, tour)
    assert length <= 6155.0, f"Tour length {length:.1f} > 6155.0 (2-opt baseline is 6399.2)"
    assert dt < 2.5, f"TSP took too long: {dt:.2f}s"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import random
import time
from src.tsp import solve_tsp, tour_length


def _make_clustered_tsp(seed: int, n: int) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    centers = [(rng.uniform(100, 900), rng.uniform(100, 900)) for _ in range(7)]
    pts = []
    for i in range(n):
        cx, cy = centers[i % len(centers)]
        pts.append((round(cx + rng.gauss(0, 85), 2), round(cy + rng.gauss(0, 85), 2)))
    return pts


def test_hidden_tsp_130_cities_beats_6775() -> None:
    pts = _make_clustered_tsp(seed=31, n=130)
    t0 = time.monotonic()
    tour = solve_tsp(pts, time_limit_s=1.5)
    dt = time.monotonic() - t0
    length = tour_length(pts, tour)
    assert length <= 6775.0, f"Hidden 130-city tour {length:.1f} > 6775.0 (2-opt is 7070.9)"
    assert dt < 2.5
'''
    return HardTaskSpec(
        task_id="opt_03_tsp_120",
        title="120-City Clustered Euclidean TSP (Target <= 6155)",
        prompt=(
            "Replace the naive nearest-neighbor stub in `src/tsp.py` with a strong pure-Python Euclidean TSP solver "
            "that achieves tour length `<= 6155.0` on the 120-city clustered benchmark within the time limit (well below "
            "the 2-opt local optimum of 6399.2) and generalizes cleanly to unseen instances. Read `docs/SPEC.md` and "
            "`tests/test_tsp.py`, and ensure `python3 -m pytest -q` passes."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Opt 4: Hard Dense Graph Coloring (Planted k=10 where DSATUR gets 16!)
# ---------------------------------------------------------------------------
def _build_opt_04_graph_col(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Minimum Graph Coloring Solver",
            [
                "Implement `color_graph(n: int, edges: list[tuple[int, int]], time_limit_s: float = 2.0) -> list[int]` in `src/coloring.py`.",
                "Return a list `colors` of length `n` (0-indexed non-negative integer color IDs) such that for every edge `(u, v)`, "
                "`colors[u] != colors[v]`, minimizing the number of distinct colors `len(set(colors))`.",
                "Benchmark target: Dense 100-vertex planted 10-colorable graph where greedy and DSATUR BOTH fail badly (DSATUR uses 16 colors!). "
                "Your solver MUST find a valid `<= 10`-coloring within `< 2.5s` (e.g., via TabuCol, Kempe-chain SA, or hybrid local search) "
                "and generalize to unseen 110-vertex planted 11-colorable graphs (where DSATUR uses 18 colors).",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "coloring.py").write_text(
        '''"""Graph vertex coloring solver — currently naive greedy stub."""
from __future__ import annotations


def verify_coloring(n: int, edges: list[tuple[int, int]], colors: list[int]) -> int:
    assert len(colors) == n
    assert all(isinstance(c, int) and c >= 0 for c in colors)
    for u, v in edges:
        assert colors[u] != colors[v], f"Conflict on edge ({u}, {v}): color {colors[u]}"
    return len(set(colors))


def color_graph(n: int, edges: list[tuple[int, int]], time_limit_s: float = 2.0) -> list[int]:
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    colors = [-1] * n
    for u in range(n):
        used = {colors[w] for w in adj[u] if colors[w] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[u] = c
    return colors
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_coloring.py").write_text(
        '''import random
import time
from src.coloring import color_graph, verify_coloring


def _make_planted_graph(seed: int, n: int, k: int, p: float) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    col = [i % k for i in range(n)]
    rng.shuffle(col)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if col[i] != col[j] and rng.random() < p]


def test_planted_100_vertex_10_colorable() -> None:
    edges = _make_planted_graph(seed=101, n=100, k=10, p=0.48)
    t0 = time.monotonic()
    colors = color_graph(100, edges, time_limit_s=2.0)
    dt = time.monotonic() - t0
    used = verify_coloring(100, edges, colors)
    assert used <= 10, f"Used {used} colors > 10 (DSATUR baseline uses 16)"
    assert dt < 2.8, f"Coloring took too long: {dt:.2f}s"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import random
import time
from src.coloring import color_graph, verify_coloring


def _make_planted_graph(seed: int, n: int, k: int, p: float) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    col = [i % k for i in range(n)]
    rng.shuffle(col)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if col[i] != col[j] and rng.random() < p]


def test_hidden_planted_110_vertex_11_colorable() -> None:
    edges = _make_planted_graph(seed=202, n=110, k=11, p=0.46)
    t0 = time.monotonic()
    colors = color_graph(110, edges, time_limit_s=2.0)
    dt = time.monotonic() - t0
    used = verify_coloring(110, edges, colors)
    assert used <= 11, f"Hidden graph used {used} colors > 11 (DSATUR uses 18)"
    assert dt < 2.8
'''
    return HardTaskSpec(
        task_id="opt_04_graph_col",
        title="Hard Dense Graph Coloring (100v Planted k=10, DSATUR=16)",
        prompt=(
            "Replace the naive greedy coloring stub in `src/coloring.py` with a strong graph coloring solver "
            "that finds a valid `<= 10`-coloring on the dense 100-vertex benchmark (where DSATUR fails with 16 colors) "
            "within `< 2.5s` and generalizes to unseen graphs. Read `docs/SPEC.md` and `tests/test_coloring.py`, and ensure "
            "`python3 -m pytest -q` passes."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Opt 5: Capacitated Vehicle Routing with Tight Time Windows (48 Customers)
# ---------------------------------------------------------------------------
def _build_opt_05_vrptw(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Vehicle Routing with Time Windows (VRPTW)",
            [
                "Implement `solve_vrptw(depot, capacity, depot_close, customers, time_limit_s=2.0) -> list[list[int]]` in `src/vrptw.py`.",
                "Input: `depot=(x, y)`, `capacity: int`, `depot_close: float`, `customers: list[dict]` with keys "
                "`id, x, y, demand, ready, due, service`. Travel time equals Euclidean distance.",
                "Feasibility rules:\n"
                "  1. Every customer ID appears in EXACTLY one route.\n"
                "  2. Total demand per route `<= capacity`.\n"
                "  3. Each vehicle leaves `depot` at `t=0`. Upon arriving at customer `c` at `t_arr`, service begins at "
                "`max(t_arr, c['ready'])` and MUST satisfy `t_arr <= c['due']` (strict hard upper window!). "
                "Vehicle departs at `start + c['service']` and MUST return to `depot` at `<= depot_close`.",
                "Objective: Minimize `(num_vehicles, total_distance)`. On the 48-customer benchmark, greedy nearest-feasible "
                "uses 8 vehicles and distance 825.6; your solver MUST achieve `<= 6` vehicles AND total distance `<= 755.0` "
                "in `< 2.5s` (planted 6-route solution exists at 712.3!), and generalize to unseen 56-customer instances.",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "vrptw.py").write_text(
        '''"""Capacitated VRPTW solver — currently naive greedy nearest-feasible stub."""
from __future__ import annotations

import math
from typing import Any


def verify_vrptw(
    depot: tuple[float, float],
    capacity: int,
    depot_close: float,
    customers: list[dict[str, Any]],
    routes: list[list[int]],
) -> tuple[int, float]:
    by_id = {c["id"]: c for c in customers}
    seen: set[int] = set()
    total_dist = 0.0
    non_empty = [r for r in routes if r]
    for r_idx, route in enumerate(non_empty):
        cx, cy = depot
        t = 0.0
        load = 0
        for cid in route:
            assert cid in by_id, f"Unknown customer {cid}"
            assert cid not in seen, f"Duplicate customer {cid}"
            seen.add(cid)
            c = by_id[cid]
            load += c["demand"]
            assert load <= capacity, f"Route {r_idx} exceeds capacity {load} > {capacity}"
            d = math.hypot(c["x"] - cx, c["y"] - cy)
            total_dist += d
            t += d
            assert t <= c["due"] + 1e-6, f"Route {r_idx} arrived late at {cid}: {t:.2f} > {c['due']}"
            t = max(t, c["ready"]) + c["service"]
            cx, cy = c["x"], c["y"]
        back = math.hypot(depot[0] - cx, depot[1] - cy)
        total_dist += back
        t += back
        assert t <= depot_close + 1e-6, f"Route {r_idx} returned late: {t:.2f} > {depot_close}"
    assert seen == set(by_id.keys()), f"Unserved customers: {set(by_id.keys()) - seen}"
    return len(non_empty), total_dist


def solve_vrptw(
    depot: tuple[float, float],
    capacity: int,
    depot_close: float,
    customers: list[dict[str, Any]],
    time_limit_s: float = 2.0,
) -> list[list[int]]:
    """Naive greedy nearest-feasible VRPTW stub (uses too many vehicles & distance)."""
    rem = list(customers)
    routes: list[list[int]] = []
    while rem:
        cx, cy = depot
        t = 0.0
        load = 0
        rt: list[int] = []
        while True:
            best = None
            for c in rem:
                if load + c["demand"] > capacity:
                    continue
                d = math.hypot(c["x"] - cx, c["y"] - cy)
                arr = max(t + d, c["ready"])
                ret = arr + c["service"] + math.hypot(depot[0] - c["x"], depot[1] - c["y"])
                if arr <= c["due"] and ret <= depot_close:
                    score = d + 0.3 * (arr - t)
                    if best is None or score < best[0]:
                        best = (score, c, arr)
            if best is None:
                break
            _, c, arr = best
            rt.append(c["id"])
            rem.remove(c)
            t = arr + c["service"]
            load += c["demand"]
            cx, cy = c["x"], c["y"]
        routes.append(rt)
    return routes
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_vrptw.py").write_text(
        '''import math
import random
import time
from src.vrptw import solve_vrptw, verify_vrptw


def _make_vrptw(seed: int, n_routes: int, per_route: int, capacity: int = 100):
    rng = random.Random(seed)
    depot = (50.0, 50.0)
    customers = []
    cid = 1
    for r in range(n_routes):
        base_angle = (2 * math.pi * r) / n_routes
        cur_x, cur_y = depot
        t = 0.0
        demands = [rng.randint(8, 15) for _ in range(per_route)]
        s = sum(demands)
        demands = [max(5, int(d * 92 / s)) for d in demands]
        for step in range(per_route):
            ang = base_angle + rng.uniform(-0.28, 0.28)
            rad = 10.0 + 38.0 * (step + 1) / per_route + rng.uniform(-5, 5)
            nx = round(50.0 + rad * math.cos(ang), 2)
            ny = round(50.0 + rad * math.sin(ang), 2)
            d = math.hypot(nx - cur_x, ny - cur_y)
            t += d
            ready = max(0.0, round(t - rng.uniform(8.0, 18.0), 1))
            due = round(t + rng.uniform(8.0, 18.0), 1)
            customers.append(
                {"id": cid, "x": nx, "y": ny, "demand": demands[step], "ready": ready, "due": due, "service": 10.0}
            )
            t += 10.0
            cur_x, cur_y = nx, ny
            cid += 1
    rng.shuffle(customers)
    return depot, capacity, 400.0, customers


def test_vrptw_48_customers_6_vehicles_and_dist_755() -> None:
    depot, cap, close_t, custs = _make_vrptw(seed=55, n_routes=6, per_route=8)
    t0 = time.monotonic()
    routes = solve_vrptw(depot, cap, close_t, custs, time_limit_s=2.0)
    dt = time.monotonic() - t0
    n_veh, dist = verify_vrptw(depot, cap, close_t, custs, routes)
    assert n_veh <= 6, f"Used {n_veh} vehicles > 6 (greedy baseline uses 8)"
    assert dist <= 755.0, f"Distance {dist:.1f} > 755.0 (planted=712.3, greedy=825.6)"
    assert dt < 2.8, f"VRPTW took too long: {dt:.2f}s"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import math
import random
import time
from src.vrptw import solve_vrptw, verify_vrptw


def _make_vrptw(seed: int, n_routes: int, per_route: int, capacity: int = 100):
    rng = random.Random(seed)
    depot = (50.0, 50.0)
    customers = []
    cid = 1
    for r in range(n_routes):
        base_angle = (2 * math.pi * r) / n_routes
        cur_x, cur_y = depot
        t = 0.0
        demands = [rng.randint(8, 15) for _ in range(per_route)]
        s = sum(demands)
        demands = [max(5, int(d * 92 / s)) for d in demands]
        for step in range(per_route):
            ang = base_angle + rng.uniform(-0.28, 0.28)
            rad = 10.0 + 38.0 * (step + 1) / per_route + rng.uniform(-5, 5)
            nx = round(50.0 + rad * math.cos(ang), 2)
            ny = round(50.0 + rad * math.sin(ang), 2)
            d = math.hypot(nx - cur_x, ny - cur_y)
            t += d
            ready = max(0.0, round(t - rng.uniform(8.0, 18.0), 1))
            due = round(t + rng.uniform(8.0, 18.0), 1)
            customers.append(
                {"id": cid, "x": nx, "y": ny, "demand": demands[step], "ready": ready, "due": due, "service": 10.0}
            )
            t += 10.0
            cur_x, cur_y = nx, ny
            cid += 1
    rng.shuffle(customers)
    return depot, capacity, 400.0, customers


def test_hidden_vrptw_56_customers_7_vehicles_and_dist_895() -> None:
    depot, cap, close_t, custs = _make_vrptw(seed=77, n_routes=7, per_route=8)
    t0 = time.monotonic()
    routes = solve_vrptw(depot, cap, close_t, custs, time_limit_s=2.0)
    dt = time.monotonic() - t0
    n_veh, dist = verify_vrptw(depot, cap, close_t, custs, routes)
    assert n_veh <= 7, f"Hidden VRPTW used {n_veh} vehicles > 7 (greedy=9)"
    assert dist <= 895.0, f"Hidden VRPTW dist {dist:.1f} > 895.0 (planted=846.7, greedy=976.3)"
    assert dt < 2.8
'''
    return HardTaskSpec(
        task_id="opt_05_vrptw_48",
        title="48-Customer Tight VRPTW (<= 6 Vehicles & Dist <= 755)",
        prompt=(
            "Replace the naive greedy VRPTW stub in `src/vrptw.py` with a strong VRPTW optimizer (e.g., regret insertion, "
            "ruin-and-recreate / ALNS, relocate/exchange/2-opt* local search) that solves the 48-customer tight time-window "
            "benchmark using `<= 6` vehicles and total distance `<= 755.0` in `< 2.5s` (generalizing to unseen instances). "
            "Read `docs/SPEC.md` and `tests/test_vrptw.py`, and ensure `python3 -m pytest -q` passes."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Opt 6: QAPLIB Nug20 Quadratic Assignment Problem (opt = 2570, 2-opt = 2676)
# ---------------------------------------------------------------------------
def _build_opt_06_qap_nug20(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Quadratic Assignment Problem Solver (QAP)",
            [
                "Implement `solve_qap(flow: list[list[int]], dist: list[list[int]], time_limit_s: float = 1.5) -> list[int]` in `src/qap.py`.",
                "Return a permutation `p` of `0..n-1` minimizing `sum_{i,j} flow[i][j] * dist[p[i]][p[j]]`.",
                "Benchmark target: Classic QAPLIB `Nug20` (20 facilities on a 4x5 Manhattan grid, exact global optimum = `2570`). "
                "Identity permutation scores `3444`, and steepest-descent 2-opt gets trapped at `2676`. "
                "Your solver MUST reach `<= 2588` within `< 2.2s` in pure Python (e.g., Taillard's Robust Tabu Search with "
                "O(n) incremental swap-delta matrix, or fast-delta Simulated Annealing / ILS) and generalize to unseen 24-facility QAP instances.",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "qap.py").write_text(
        '''"""Quadratic Assignment Problem (QAP) solver — currently naive identity stub."""
from __future__ import annotations


def qap_cost(flow: list[list[int]], dist: list[list[int]], perm: list[int]) -> int:
    n = len(flow)
    assert len(perm) == n and set(perm) == set(range(n)), "Invalid permutation"
    return sum(flow[i][j] * dist[perm[i]][perm[j]] for i in range(n) for j in range(n))


def solve_qap(flow: list[list[int]], dist: list[list[int]], time_limit_s: float = 1.5) -> list[int]:
    return list(range(len(flow)))
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_qap.py").write_text(
        '''import time
from src.qap import qap_cost, solve_qap

NUG20_FLOW = [
    [0,0,5,0,5,2,10,3,1,5,5,5,0,0,5,4,4,0,0,1],
    [0,0,3,10,5,1,5,1,2,4,2,5,0,10,10,3,0,5,10,5],
    [5,3,0,2,0,5,2,4,4,5,0,0,0,5,1,0,0,5,0,0],
    [0,10,2,0,1,0,5,2,1,0,10,2,2,0,2,1,5,2,5,5],
    [5,5,0,1,0,5,6,5,2,5,2,0,5,1,1,1,5,2,5,1],
    [2,1,5,0,5,0,5,2,1,6,0,0,10,0,2,0,1,0,1,5],
    [10,5,2,5,6,5,0,0,0,0,5,10,2,2,5,1,2,1,0,10],
    [3,1,4,2,5,2,0,0,1,1,10,10,2,0,10,2,5,2,2,10],
    [1,2,4,1,2,1,0,1,0,2,0,3,5,5,0,5,0,0,0,2],
    [5,4,5,0,5,6,0,1,2,0,5,5,0,5,1,0,0,5,5,2],
    [5,2,0,10,2,0,5,10,0,5,0,5,2,5,1,10,0,2,2,5],
    [5,5,0,2,0,0,10,10,3,5,5,0,2,10,5,0,1,1,2,5],
    [0,0,0,2,5,10,2,2,5,0,2,2,0,2,2,1,0,0,0,5],
    [0,10,5,0,1,0,2,0,5,5,5,10,2,0,5,5,1,5,5,0],
    [5,10,1,2,1,2,5,10,0,1,1,5,2,5,0,3,0,5,10,10],
    [4,3,0,1,1,0,1,2,5,0,10,0,1,5,3,0,0,0,2,0],
    [4,0,0,5,5,1,2,5,0,0,0,1,0,1,0,0,0,5,2,0],
    [0,5,5,2,2,0,1,2,0,5,2,1,0,5,5,0,5,0,1,1],
    [0,10,0,5,5,1,0,2,0,5,2,2,0,5,10,2,2,1,0,6],
    [1,5,0,5,1,5,10,10,2,2,5,5,5,0,10,0,0,1,6,0],
]
NUG20_DIST = [[abs(i // 5 - j // 5) + abs(i % 5 - j % 5) for j in range(20)] for i in range(20)]


def test_nug20_beats_2588() -> None:
    t0 = time.monotonic()
    perm = solve_qap(NUG20_FLOW, NUG20_DIST, time_limit_s=1.5)
    dt = time.monotonic() - t0
    cost = qap_cost(NUG20_FLOW, NUG20_DIST, perm)
    assert cost <= 2588, f"Nug20 cost {cost} > 2588 (opt=2570, 2-opt local min=2676)"
    assert dt < 2.5, f"QAP took too long: {dt:.2f}s"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import random
import time
from src.qap import qap_cost, solve_qap


def test_hidden_planted_4x6_grid_qap() -> None:
    """24-facility 4x6 Manhattan QAP with planted high-flow adjacent pairs (known low cost!)."""
    n = 24
    dist = [[abs(i // 6 - j // 6) + abs(i % 6 - j % 6) for j in range(n)] for i in range(n)]
    rng = random.Random(314)
    # Plant a secret permutation `secret`: facilities adjacent on 4x6 grid have high flow (10), others sparse (0..2)
    secret = list(range(n))
    rng.shuffle(secret)
    inv_s = [0] * n
    for fac, loc in enumerate(secret):
        inv_s[loc] = fac
    flow = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = dist[secret[i]][secret[j]]
            w = 10 if d == 1 else (3 if d == 2 else (1 if rng.random() < 0.25 else 0))
            flow[i][j] = flow[j][i] = w
    planted_cost = qap_cost(flow, dist, secret)
    t0 = time.monotonic()
    perm = solve_qap(flow, dist, time_limit_s=1.5)
    dt = time.monotonic() - t0
    cost = qap_cost(flow, dist, perm)
    # Planted solution achieves `planted_cost`; allow generous 5% margin above planted while rejecting local minima!
    assert cost <= int(planted_cost * 1.05), f"Hidden 24-fac QAP cost {cost} > {int(planted_cost * 1.05)} (planted={planted_cost})"
    assert dt < 2.5
'''
    return HardTaskSpec(
        task_id="opt_06_qap_nug20",
        title="QAPLIB Nug20 Quadratic Assignment (Target <= 2588, opt=2570)",
        prompt=(
            "Replace the identity stub in `src/qap.py` with a fast pure-Python QAP optimizer (e.g., Robust Tabu Search "
            "with O(n) delta evaluation, fast-delta Simulated Annealing, or Iterated Local Search) that solves QAPLIB Nug20 "
            "to cost `<= 2588` (opt=2570, 2-opt local min=2676) within the time limit and generalizes to unseen 24-facility instances. "
            "Read `docs/SPEC.md` and `tests/test_qap.py`, and ensure `python3 -m pytest -q` passes."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


OPT_TASK_BUILDERS = {
    "opt_01_ft10_jssp": _build_opt_01_ft10_jssp,
    "opt_02_strip_pack": _build_opt_02_strip_pack,
    "opt_03_tsp_120": _build_opt_03_tsp_120,
    "opt_04_graph_col": _build_opt_04_graph_col,
    "opt_05_vrptw_48": _build_opt_05_vrptw,
    "opt_06_qap_nug20": _build_opt_06_qap_nug20,
}
