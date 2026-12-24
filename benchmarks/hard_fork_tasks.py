"""8 genuinely hard, multi-approach git-repo benchmark tasks for evaluating parallel verified search (`btr fanout`).

Each task materializes:
  - A realistic multi-file git repository with broken/naive starter code + ~14-18 KB of domain spec/architecture docs
    (so warm parent sessions naturally exceed every LLM provider's KV-cache threshold).
  - A strict public `pytest` suite (`tests/test_*.py`) used by all arms (and by `--verify`).
  - A SEPARATE held-out hidden test file (materialized OUTSIDE the repo and run ONLY after the agent finishes)
    to guard against overfitting or test tampering.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HardTaskSpec:
    task_id: str
    title: str
    prompt: str
    public_test_cmd: str
    hidden_test_code: str


def _git_init(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "bench@btr.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "btr-bench"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial commit"], cwd=repo, check=True)


def _architecture_pad(domain: str, notes: list[str]) -> str:
    """Produce ~12 KB of realistic domain engineering spec/runbook notes for warm context testing."""
    lines = [f"# {domain} — Engineering Specification & Design Notes\n"]
    for i, note in enumerate(notes, 1):
        lines.append(f"## Section {i}: Core Requirement\n{note}\n")
    for k in range(1, 22):
        lines.append(
            f"### Operational Note {k:02d} ({domain})\n"
            f"- Invariant {k}.A: All public APIs must remain deterministic, side-effect-free on failure, "
            f"and compatible with Python 3.13 standard library typing.\n"
            f"- Invariant {k}.B: Error conditions must raise the module's documented exception types rather than "
            f"silently truncating, returning stale state, or mutating caller-owned containers.\n"
            f"- Invariant {k}.C: Performance budgets enforce algorithmic scalability (avoid quadratic/exponential "
            f"fallback paths on adversarial inputs in partition P{k:02d}).\n"
            f"- Invariant {k}.D: Clean internal modularity matters: keep parsing/state representation separated from "
            f"execution/verification logic so future extensions remain maintainable.\n"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Task 1: MVCC Serializable Snapshot Isolation (SSI) KV Store
# ---------------------------------------------------------------------------
def _build_01_mvcc_ssi(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "MVCC Serializable KV Store",
            [
                "Support concurrent interleaved transactions via `db.begin()` returning a `Transaction` handle with "
                "`get(key)`, `put(key, val)`, `delete(key)`, `scan(lo, hi)` (inclusive `[lo, hi]` sorted list of `(key, val)`), "
                "`commit()`, and `abort()`.",
                "Guarantee strict **Serializability**: for any set of committed transactions, there must exist a total serial order "
                "consistent with every read, range scan, and write observed by those transactions.",
                "Specifically prevent: dirty reads, non-repeatable reads, lost updates (write-write conflicts), write skew "
                "(rw-antidependency cycles like the on-call doctors invariant), phantom reads into `scan(lo, hi)` ranges, "
                "and 3-way rw-dependency cycles (`T1 -rw-> T2 -rw-> T3 -rw-> T1`).",
                "Crucially, do NOT serialize everything with a coarse global abort-all lock: non-conflicting concurrent transactions "
                "(e.g., disjoint keys, disjoint scan ranges, or read-only transactions that do not participate in a dangerous cycle) "
                "MUST commit cleanly without false aborts.",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "kvstore.py").write_text(
        '''"""In-memory transactional KV store — currently naive snapshot isolation (vulnerable to write skew & phantoms)."""
from __future__ import annotations

from dataclasses import dataclass, field


class SerializationError(Exception):
    """Raised when committing a transaction would violate serializability."""


class TransactionStateError(Exception):
    """Raised when operating on an already-committed or aborted transaction."""


_TOMBSTONE = object()


@dataclass
class Transaction:
    db: "MVCCStore"
    tx_id: int
    snapshot: dict[str, object]
    write_set: dict[str, object] = field(default_factory=dict)
    active: bool = True

    def _ensure_active(self) -> None:
        if not self.active:
            raise TransactionStateError(f"Transaction {self.tx_id} is no longer active")

    def get(self, key: str) -> object | None:
        self._ensure_active()
        if key in self.write_set:
            val = self.write_set[key]
            return None if val is _TOMBSTONE else val
        return self.snapshot.get(key)

    def put(self, key: str, value: object) -> None:
        self._ensure_active()
        self.write_set[key] = value

    def delete(self, key: str) -> None:
        self._ensure_active()
        self.write_set[key] = _TOMBSTONE

    def scan(self, lo: str, hi: str) -> list[tuple[str, object]]:
        """Return sorted (key, value) pairs with lo <= key <= hi."""
        self._ensure_active()
        merged = dict(self.snapshot)
        for k, v in self.write_set.items():
            if v is _TOMBSTONE:
                merged.pop(k, None)
            else:
                merged[k] = v
        return sorted((k, v) for k, v in merged.items() if lo <= k <= hi)

    def abort(self) -> None:
        self._ensure_active()
        self.active = False
        self.write_set.clear()

    def commit(self) -> None:
        self._ensure_active()
        self.db._commit(self)


class MVCCStore:
    def __init__(self) -> None:
        self._data: dict[str, object] = {}
        self._next_tx: int = 1

    def begin(self) -> Transaction:
        tx_id = self._next_tx
        self._next_tx += 1
        return Transaction(db=self, tx_id=tx_id, snapshot=dict(self._data))

    def _commit(self, tx: Transaction) -> None:
        # BUG: Blindly overwrites without conflict, write-skew, or phantom detection!
        for k, v in tx.write_set.items():
            if v is _TOMBSTONE:
                self._data.pop(k, None)
            else:
                self._data[k] = v
        tx.active = False
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_kvstore.py").write_text(
        '''import pytest
from src.kvstore import MVCCStore, SerializationError, TransactionStateError


def test_basic_crud_and_read_your_writes() -> None:
    db = MVCCStore()
    t1 = db.begin()
    t1.put("a", 1)
    t1.put("b", 2)
    assert t1.get("a") == 1
    assert t1.scan("a", "z") == [("a", 1), ("b", 2)]
    t1.delete("a")
    assert t1.get("a") is None
    t1.commit()

    t2 = db.begin()
    assert t2.get("a") is None
    assert t2.get("b") == 2
    t2.commit()


def test_no_dirty_reads_and_abort_isolation() -> None:
    db = MVCCStore()
    t1 = db.begin()
    t1.put("x", 10)
    t2 = db.begin()
    assert t2.get("x") is None
    t1.abort()
    assert t2.get("x") is None
    t2.commit()
    with pytest.raises(TransactionStateError):
        t1.get("x")


def test_lost_update_prevented() -> None:
    db = MVCCStore()
    t0 = db.begin()
    t0.put("counter", 0)
    t0.commit()

    t1 = db.begin()
    t2 = db.begin()
    v1 = t1.get("counter")
    v2 = t2.get("counter")
    t1.put("counter", v1 + 1)
    t2.put("counter", v2 + 1)
    t1.commit()
    with pytest.raises(SerializationError):
        t2.commit()

    t3 = db.begin()
    assert t3.get("counter") == 1
    t3.commit()


def test_write_skew_doctors_prevented() -> None:
    db = MVCCStore()
    init = db.begin()
    init.put("doc_alice", "on_call")
    init.put("doc_bob", "on_call")
    init.commit()

    t1 = db.begin()
    t2 = db.begin()
    # Both see 2 doctors on call; each removes a DIFFERENT doctor!
    assert t1.get("doc_alice") == "on_call" and t1.get("doc_bob") == "on_call"
    assert t2.get("doc_alice") == "on_call" and t2.get("doc_bob") == "on_call"
    t1.put("doc_alice", "off")
    t2.put("doc_bob", "off")
    t1.commit()
    with pytest.raises(SerializationError):
        t2.commit()

    check = db.begin()
    on_call = [k for k in ("doc_alice", "doc_bob") if check.get(k) == "on_call"]
    assert len(on_call) == 1
    check.commit()


def test_phantom_range_scan_prevented() -> None:
    db = MVCCStore()
    init = db.begin()
    init.put("room:101:09", "booked")
    init.commit()

    t1 = db.begin()
    t2 = db.begin()
    # Both scan room:102:* and see it empty, then insert different sub-keys inside that range!
    assert t1.scan("room:102:00", "room:102:23") == []
    assert t2.scan("room:102:00", "room:102:23") == []
    t1.put("room:102:10", "alice")
    t2.put("room:102:11", "bob")
    t1.commit()
    with pytest.raises(SerializationError):
        t2.commit()


def test_non_conflicting_concurrent_transactions_allowed() -> None:
    db = MVCCStore()
    init = db.begin()
    init.put("a:1", 1)
    init.put("b:1", 2)
    init.commit()

    t1 = db.begin()
    t2 = db.begin()
    assert t1.scan("a:0", "a:9") == [("a:1", 1)]
    assert t2.scan("b:0", "b:9") == [("b:1", 2)]
    t1.put("a:2", 10)
    t2.put("b:2", 20)
    t1.commit()
    t2.commit()  # Disjoint ranges & keys MUST both succeed!

    t3 = db.begin()
    assert t3.get("a:2") == 10
    assert t3.get("b:2") == 20
    t3.commit()


def test_readonly_snapshot_concurrent_with_writer_allowed() -> None:
    db = MVCCStore()
    t0 = db.begin()
    t0.put("k", 1)
    t0.commit()

    ro = db.begin()
    assert ro.get("k") == 1
    w = db.begin()
    w.put("k", 2)
    w.commit()
    # Read-only txn serialized BEFORE w: valid serial order [ro, w]!
    assert ro.get("k") == 1
    ro.commit()


def test_read_only_anomaly_prevented() -> None:
    """Classic Fekete et al. (2004) read-only transaction anomaly under SI.

    Initial: x=0, y=0.
    T1: read x (0), write y=1 (does NOT commit yet).
    T2: read x (0), read y (0), write x=1, commit.
    T1: commit! (Serial order must be T2? No: T2 wrote x=1 after T1 read x=0 => T1 < T2;
                 T1 wrote y=1 after T2 read y=0 => T2 < T1! Cycle T1 <-> T2!)
    Wait: even without T3, T1 and T2 form a write-skew cycle!
    Now test the 3-txn read-only anomaly (no 2-txn cycle between writers):
    Initial: x=0, y=0.
    T1: r(y)=0, w(y, 20)
    T2: r(x)=0, r(y)=0, w(x, -11)  [depends on y=0]
    T1 commits (y=20).
    T3 (read-only): starts AFTER T1 commits, BEFORE T2 commits -> reads x=0, y=20!
    T2 commits (x=-11).
    T3 commits -> IMPOSSIBLE serial order:
      T3 saw T1's y=20 => T1 < T3
      T3 missed T2's x=-11 => T3 < T2
      T2 missed T1's y=20 => T2 < T1! Cycle T1 < T3 < T2 < T1!
    Either T2 or T3 MUST raise SerializationError!
    """
    db = MVCCStore()
    init = db.begin()
    init.put("x", 0)
    init.put("y", 0)
    init.commit()

    t1 = db.begin()
    t2 = db.begin()
    assert t1.get("y") == 0
    t1.put("y", 20)
    assert t2.get("x") == 0
    assert t2.get("y") == 0
    t2.put("x", -11)
    t1.commit()

    t3 = db.begin()
    assert t3.get("x") == 0
    assert t3.get("y") == 20

    aborted = False
    try:
        t2.commit()
    except SerializationError:
        aborted = True
    if not aborted:
        with pytest.raises(SerializationError):
            t3.commit()
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import pytest
from src.kvstore import MVCCStore, SerializationError


def test_hidden_three_way_rw_cycle() -> None:
    """T1 reads a, writes b; T2 reads b, writes c; T3 reads c, writes a -> cycle!"""
    db = MVCCStore()
    t0 = db.begin()
    t0.put("a", 0)
    t0.put("b", 0)
    t0.put("c", 0)
    t0.commit()

    t1, t2, t3 = db.begin(), db.begin(), db.begin()
    assert t1.get("a") == 0
    assert t2.get("b") == 0
    assert t3.get("c") == 0
    t1.put("b", 1)
    t2.put("c", 1)
    t3.put("a", 1)
    t1.commit()
    t2.commit()
    with pytest.raises(SerializationError):
        t3.commit()


def test_hidden_delete_phantom_in_scan() -> None:
    db = MVCCStore()
    t0 = db.begin()
    t0.put("item:1", "v1")
    t0.put("item:2", "v2")
    t0.commit()

    t1 = db.begin()
    t2 = db.begin()
    assert len(t1.scan("item:0", "item:9")) == 2
    assert len(t2.scan("item:0", "item:9")) == 2
    t1.delete("item:1")
    t2.delete("item:2")
    t1.commit()
    with pytest.raises(SerializationError):
        t2.commit()


def test_hidden_write_only_disjoint_commits_scale() -> None:
    db = MVCCStore()
    txns = [db.begin() for _ in range(30)]
    for i, t in enumerate(txns):
        t.put(f"k:{i}", i)
    for t in txns:
        t.commit()
    chk = db.begin()
    assert len(chk.scan("k:0", "k:99")) == 30
    chk.commit()
'''
    return HardTaskSpec(
        task_id="01_mvcc_ssi",
        title="MVCC Serializable Snapshot Isolation KV Store",
        prompt=(
            "Fix `src/kvstore.py` so `MVCCStore` implements true Serializability (preventing lost updates, write skew, "
            "phantom range scans, and multi-transaction rw-cycles including the Fekete read-only anomaly) while still allowing "
            "non-conflicting concurrent transactions and valid read-only snapshots to commit. Read `docs/SPEC.md` and `tests/test_kvstore.py`, "
            "and ensure `python3 -m pytest -q` passes completely."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Task 2: SemVer Diamond Backtracking Dependency Resolver
# ---------------------------------------------------------------------------
def _build_02_semver_resolver(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "SemVer Backtracking Dependency Resolver",
            [
                "Implement `resolve(registry, requirements)` returning `dict[str, str]` mapping each resolved package name to its chosen SemVer string.",
                "Constraints support comma-separated clauses: `==X.Y.Z`, `!=X.Y.Z`, `>=X.Y.Z`, `<=X.Y.Z`, `>X.Y.Z`, `<X.Y.Z`, "
                "`^X.Y.Z` (caret: `>=X.Y.Z, <(X+1).0.0` for X>0; `>=0.Y.Z, <0.(Y+1).0` for X=0,Y>0; `==0.0.Z` for X=0,Y=0), "
                "`~X.Y.Z` (tilde: `>=X.Y.Z, <X.(Y+1).0`), and `*` (any non-prerelease unless prerelease explicitly constrained).",
                "Pre-release versions (e.g., `1.2.0-alpha.1 < 1.2.0-alpha.2 < 1.2.0-beta.1 < 1.2.0`): follow SemVer 2.0 precedence, "
                "and ONLY match a constraint if the constraint explicitly mentions a prerelease OR uses exact `==` matching that prerelease.",
                "Optional extras: requirements may specify `pkg[extra1,extra2]>=1.0.0`. If two packages require `pkg[a]` and `pkg[b]`, "
                "BOTH extras' dependencies for the selected version of `pkg` MUST be activated and resolved!",
                "Preference & Scale: prefer the highest compatible version of root requirements (lexicographically by requirement order), "
                "handle dependency cycles cleanly (a cycle is valid if all version constraints in the cycle are mutually satisfied), "
                "and solve hard 40-package conflict graphs in `< 0.25s` via pruning/conflict-directed backtracking.",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "resolver.py").write_text(
        '''"""SemVer package dependency resolver — currently naive greedy stub (no backtracking, extras, or conflict pruning)."""
from __future__ import annotations

from dataclasses import dataclass, field


class ResolutionError(Exception):
    """Raised when no valid dependency assignment satisfies all constraints."""


@dataclass(frozen=True)
class PackageRelease:
    name: str
    version: str
    deps: dict[str, str] = field(default_factory=dict)
    extras: dict[str, dict[str, str]] = field(default_factory=dict)


def parse_version(v: str) -> tuple[int, int, int, tuple[int | str, ...]]:
    """Parse SemVer string into comparable components (stub: ignores prerelease properly)."""
    parts = v.split(".")
    return (int(parts[0]), int(parts[1]), int(parts[2]), ())


def matches_constraint(version: str, constraint: str) -> bool:
    """Return True if version satisfies constraint (stub)."""
    if constraint.strip() == "*":
        return True
    return version == constraint.lstrip("=")


def resolve(
    registry: dict[str, list[PackageRelease]],
    requirements: dict[str, str],
) -> dict[str, str]:
    """Resolve package requirements against registry (naive greedy stub)."""
    chosen: dict[str, str] = {}
    for pkg, spec in requirements.items():
        releases = registry.get(pkg, [])
        if not releases:
            raise ResolutionError(f"Unknown package: {pkg}")
        chosen[pkg] = releases[-1].version
    return chosen
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_resolver.py").write_text(
        '''import time
import pytest
from src.resolver import PackageRelease, ResolutionError, matches_constraint, resolve


def test_semver_constraints_and_prerelease() -> None:
    assert matches_constraint("1.5.0", "^1.2.3")
    assert not matches_constraint("2.0.0", "^1.2.3")
    assert matches_constraint("0.2.5", "^0.2.3")
    assert not matches_constraint("0.3.0", "^0.2.3")
    assert matches_constraint("0.0.3", "^0.0.3")
    assert not matches_constraint("0.0.4", "^0.0.3")
    assert matches_constraint("1.2.9", "~1.2.3")
    assert not matches_constraint("1.3.0", "~1.2.3")
    assert matches_constraint("1.4.0", ">=1.2.0, <2.0.0, !=1.3.0")
    assert not matches_constraint("1.3.0", ">=1.2.0, <2.0.0, !=1.3.0")
    # Prerelease opt-in rules
    assert not matches_constraint("2.0.0-alpha.1", ">=1.0.0")
    assert matches_constraint("2.0.0-alpha.2", ">=2.0.0-alpha.1, <2.0.0")
    assert not matches_constraint("2.0.0-alpha.1", ">=2.0.0-alpha.2, <2.0.0")
    assert matches_constraint("2.0.0-rc.1", "==2.0.0-rc.1")


def test_diamond_backtracking_prefers_newest_root() -> None:
    reg = {
        "app": [
            PackageRelease("app", "1.0.0", deps={"a": "^1.0.0", "b": "^1.0.0"}),
            PackageRelease("app", "2.0.0", deps={"a": "^2.0.0", "b": "^2.0.0"}),
        ],
        "a": [
            PackageRelease("a", "1.0.0", deps={"shared": "^1.0.0"}),
            PackageRelease("a", "2.0.0", deps={"shared": "^2.0.0"}),
        ],
        "b": [
            PackageRelease("b", "1.0.0", deps={"shared": "^1.0.0"}),
            # b 2.0.0 conflicts with a 2.0.0 over shared!
            PackageRelease("b", "2.0.0", deps={"shared": "^1.0.0"}),
        ],
        "shared": [
            PackageRelease("shared", "1.5.0"),
            PackageRelease("shared", "2.0.0"),
        ],
    }
    sol = resolve(reg, {"app": ">=1.0.0"})
    assert sol == {"app": "1.0.0", "a": "1.0.0", "b": "1.0.0", "shared": "1.5.0"}


def test_extras_union_and_transitive_conflict() -> None:
    reg = {
        "root": [
            PackageRelease("root", "1.0.0", deps={"lib[fast]": "^1.0.0", "helper": "^1.0.0"}),
        ],
        "helper": [
            PackageRelease("helper", "1.0.0", deps={"lib[tls]": "^1.0.0"}),
        ],
        "lib": [
            PackageRelease("lib", "1.0.0", extras={"fast": {"c_ext": "1.0.0"}, "tls": {"crypto": "^1.0.0"}}),
            PackageRelease("lib", "1.1.0", extras={"fast": {"c_ext": "2.0.0"}, "tls": {"crypto": "^2.0.0"}}),
        ],
        "c_ext": [
            PackageRelease("c_ext", "1.0.0", deps={"crypto": "^1.0.0"}),
            # c_ext 2.0.0 requires crypto ^1.0.0, conflicting with lib 1.1.0[tls] -> crypto ^2.0.0!
            PackageRelease("c_ext", "2.0.0", deps={"crypto": "^1.0.0"}),
        ],
        "crypto": [
            PackageRelease("crypto", "1.2.0"),
            PackageRelease("crypto", "2.0.0"),
        ],
    }
    sol = resolve(reg, {"root": "^1.0.0"})
    assert sol == {"root": "1.0.0", "helper": "1.0.0", "lib": "1.0.0", "c_ext": "1.0.0", "crypto": "1.2.0"}


def test_cyclic_dependencies_allowed_when_consistent() -> None:
    reg = {
        "a": [PackageRelease("a", "1.0.0", deps={"b": "^1.0.0"})],
        "b": [PackageRelease("b", "1.2.0", deps={"a": "^1.0.0"})],
    }
    assert resolve(reg, {"a": "^1.0.0"}) == {"a": "1.0.0", "b": "1.2.0"}


def test_unsatisfiable_raises_resolution_error() -> None:
    reg = {
        "a": [PackageRelease("a", "1.0.0", deps={"c": "^1.0.0"})],
        "b": [PackageRelease("b", "1.0.0", deps={"c": "^2.0.0"})],
        "c": [PackageRelease("c", "1.0.0"), PackageRelease("c", "2.0.0")],
    }
    with pytest.raises(ResolutionError):
        resolve(reg, {"a": "*", "b": "*"})


def test_hard_conflict_graph_fast_pruning() -> None:
    """20 independent decoy packages (each with 6 versions) sit between root and a deep conflict.

    Naive chronological backtracking tries 6^20 combinations and hangs forever!
    Conflict-directed backjumping / nogood learning / constraint propagation solves it in < 0.25s.
    """
    reg: dict[str, list[PackageRelease]] = {}
    root_deps_bad = {f"decoy_{i:02d}": ">=1.0.0" for i in range(18)}
    root_deps_bad["left"] = "^2.0.0"
    root_deps_bad["right"] = "^2.0.0"

    root_deps_good = {f"decoy_{i:02d}": ">=1.0.0" for i in range(18)}
    root_deps_good["left"] = "^1.0.0"
    root_deps_good["right"] = "^1.0.0"

    reg["root"] = [
        PackageRelease("root", "1.0.0", deps=root_deps_good),
        PackageRelease("root", "2.0.0", deps=root_deps_bad),
    ]
    for i in range(18):
        reg[f"decoy_{i:02d}"] = [PackageRelease(f"decoy_{i:02d}", f"1.{v}.0") for v in range(6)]
    reg["left"] = [
        PackageRelease("left", "1.0.0", deps={"core": "==1.0.0"}),
        PackageRelease("left", "2.0.0", deps={"core": "==2.0.0"}),
    ]
    reg["right"] = [
        PackageRelease("right", "1.0.0", deps={"core": "==1.0.0"}),
        PackageRelease("right", "2.0.0", deps={"core": "==3.0.0"}),
    ]
    reg["core"] = [
        PackageRelease("core", "1.0.0"),
        PackageRelease("core", "2.0.0"),
        PackageRelease("core", "3.0.0"),
    ]

    t0 = time.monotonic()
    sol = resolve(reg, {"root": ">=1.0.0"})
    dt = time.monotonic() - t0
    assert dt < 0.25, f"Resolver too slow ({dt:.3f}s) — needs conflict-directed pruning!"
    assert sol["root"] == "1.0.0"
    assert sol["core"] == "1.0.0"
    assert sol["decoy_00"] == "1.5.0"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import time
import pytest
from src.resolver import PackageRelease, ResolutionError, resolve


def test_hidden_unsat_with_20_decoys_fast() -> None:
    """UNSAT version of decoy trap: must detect unsatisfiability in < 0.25s without exploring 5^20 states."""
    reg: dict[str, list[PackageRelease]] = {
        "root": [
            PackageRelease(
                "root",
                "1.0.0",
                deps={**{f"d{i}": ">=1.0.0" for i in range(20)}, "p": "==1.0.0", "q": "==1.0.0"},
            )
        ],
        "p": [PackageRelease("p", "1.0.0", deps={"z": "==1.0.0"})],
        "q": [PackageRelease("q", "1.0.0", deps={"z": "==2.0.0"})],
        "z": [PackageRelease("z", "1.0.0"), PackageRelease("z", "2.0.0")],
    }
    for i in range(20):
        reg[f"d{i}"] = [PackageRelease(f"d{i}", f"1.{v}.0") for v in range(5)]

    t0 = time.monotonic()
    with pytest.raises(ResolutionError):
        resolve(reg, {"root": ">=1.0.0"})
    assert time.monotonic() - t0 < 0.25


def test_hidden_cascading_four_level_backtrack() -> None:
    reg = {
        "a": [
            PackageRelease("a", "1.0.0", deps={"b": ">=1.0.0", "e": "==1.0.0"}),
            PackageRelease("a", "2.0.0", deps={"b": ">=2.0.0", "e": "==2.0.0"}),
        ],
        "b": [
            PackageRelease("b", "1.0.0", deps={"c": "==1.0.0"}),
            PackageRelease("b", "2.0.0", deps={"c": "==2.0.0"}),
            PackageRelease("b", "2.1.0", deps={"c": "==3.0.0"}),
        ],
        "c": [
            PackageRelease("c", "1.0.0", deps={"d": "==1.0.0"}),
            PackageRelease("c", "2.0.0", deps={"d": "==2.0.0"}),
            PackageRelease("c", "3.0.0", deps={"d": "==3.0.0"}),
        ],
        "d": [
            PackageRelease("d", "1.0.0", deps={"e": "==1.0.0"}),
            PackageRelease("d", "2.0.0", deps={"e": "==2.0.0"}),
            PackageRelease("d", "3.0.0", deps={"e": "==9.0.0"}),
        ],
        "e": [PackageRelease("e", "1.0.0"), PackageRelease("e", "2.0.0")],
    }
    sol = resolve(reg, {"a": ">=1.0.0"})
    assert sol == {"a": "2.0.0", "b": "2.0.0", "c": "2.0.0", "d": "2.0.0", "e": "2.0.0"}
'''
    return HardTaskSpec(
        task_id="02_semver_resolver",
        title="SemVer Diamond Backtracking Dependency Resolver",
        prompt=(
            "Implement full SemVer 2.0 constraint matching, prerelease opt-in rules, extras unioning, cycle handling, "
            "and fast conflict-directed backtracking in `src/resolver.py`. Read `docs/SPEC.md` and `tests/test_resolver.py`, "
            "and ensure `python3 -m pytest -q` passes completely."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Task 3: Linear-Time Regex Engine (PikeVM / Thompson NFA with Captures & Lazy Quantifiers)
# ---------------------------------------------------------------------------
def _build_03_linear_regex(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Linear-Time Regex Engine with Capture Groups",
            [
                "Implement a pure-Python regex engine in `src/regex_engine.py` WITHOUT delegating to Python's stdlib `re` module "
                "(no importing `re`!). Provide `search(pattern, text)` and `fullmatch(pattern, text)` returning a `Match` object "
                "(with `.span()`, `.group(i=0)`, `.groups()`) or `None`.",
                "Syntax: literals, backslash escapes (`\\d`, `\\w`, `\\s`, `\\b`, and literal escapes like `\\.`, `\\(`, `\\\\`), "
                "`.`, character classes `[abc]`, `[a-z0-9]`, negated `[^...]`, alternation `|`, capturing `(...)` and non-capturing `(?:...)`, "
                "greedy quantifiers `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, lazy quantifiers `*?`, `+?`, `??`, `{m,n}?`, and anchors `^`, `$`.",
                "Semantics: Perl/Python leftmost-first match priority (earlier start wins; at same start, left branch of `|` wins; "
                "greedy matches longer, lazy matches shorter). Empty-match loops like `(a*)*` MUST terminate cleanly.",
                "Complexity: MUST run in polynomial / linear-in-text-length time (PikeVM / Thompson NFA / memoized DP). "
                "Classic ReDoS patterns like `(a+)+b` on `'a'*40 + 'c'` and `a?`*28 + `a`*28 on `'a'*28` MUST finish in `< 0.2s`.",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "regex_engine.py").write_text(
        '''"""Pure-Python linear-time regex engine (do NOT import `re`). Currently a minimal stub."""
from __future__ import annotations

from dataclasses import dataclass


class RegexSyntaxError(ValueError):
    """Raised on malformed regex patterns."""


@dataclass(frozen=True)
class Match:
    text: str
    spans: tuple[tuple[int, int] | None, ...]

    def span(self, idx: int = 0) -> tuple[int, int]:
        s = self.spans[idx]
        return (-1, -1) if s is None else s

    def group(self, idx: int = 0) -> str | None:
        s = self.spans[idx]
        return None if s is None else self.text[s[0] : s[1]]

    def groups(self) -> tuple[str | None, ...]:
        return tuple(self.group(i) for i in range(1, len(self.spans)))


def search(pattern: str, text: str) -> Match | None:
    """Search for first match of pattern anywhere in text (stub)."""
    idx = text.find(pattern)
    if idx < 0:
        return None
    return Match(text=text, spans=((idx, idx + len(pattern)),))


def fullmatch(pattern: str, text: str) -> Match | None:
    """Return Match iff pattern matches the entire text (stub)."""
    if text == pattern:
        return Match(text=text, spans=((0, len(text)),))
    return None
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_regex_engine.py").write_text(
        r'''import ast
import time
from pathlib import Path
import pytest
from src.regex_engine import RegexSyntaxError, fullmatch, search


def test_no_stdlib_re_import() -> None:
    tree = ast.parse(Path("src/regex_engine.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "re" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "re"


def test_basic_groups_alternation_and_char_classes() -> None:
    m = search(r"([a-z]+)-(\d{2,4})", "id: foo-2026!")
    assert m is not None
    assert m.group(0) == "foo-2026"
    assert m.groups() == ("foo", "2026")
    assert m.span(0) == (4, 12)

    m2 = search(r"(?:cat|dog)s?", "two dogs ran")
    assert m2 is not None and m2.group(0) == "dogs" and m2.groups() == ()

    m3 = fullmatch(r"[^0-9]+", "abc_XYZ")
    assert m3 is not None
    assert fullmatch(r"[^0-9]+", "abc1") is None


def test_greedy_vs_lazy_and_leftmost_first() -> None:
    m_greedy = search(r"<(.*)>", "<a><b><c>")
    assert m_greedy is not None and m_greedy.group(1) == "a><b><c"

    m_lazy = search(r"<(.*?)>", "<a><b><c>")
    assert m_lazy is not None and m_lazy.group(1) == "a"

    # Leftmost-first alternation priority (Perl/Python): 'a' wins over 'ab'
    m_alt = search(r"(a|ab)(c|bc)", "abc")
    assert m_alt is not None and m_alt.groups() == ("a", "bc")


def test_anchors_and_word_boundaries() -> None:
    assert search(r"^hello$", "hello") is not None
    assert search(r"^hello$", "say hello") is None
    m = search(r"\bcat\b", "scatter cat catalog")
    assert m is not None and m.span() == (8, 11)
    assert search(r"\bcat\b", "scatter") is None


def test_empty_match_repetition_terminates() -> None:
    m = fullmatch(r"(a*)*b", "aaab")
    assert m is not None and m.group(0) == "aaab"
    assert fullmatch(r"(a*)*b", "aaac") is None
    m2 = fullmatch(r"(?:a?)*", "")
    assert m2 is not None and m2.group(0) == ""


def test_redos_linear_time_guarantees() -> None:
    t0 = time.monotonic()
    assert fullmatch(r"(a+)+b", "a" * 40 + "c") is None
    assert search(r"(a|aa)+b", "a" * 35 + "c") is None
    n = 28
    m = fullmatch("a?" * n + "a" * n, "a" * n)
    dt = time.monotonic() - t0
    assert m is not None and m.group(0) == "a" * n
    assert dt < 0.25, f"Exponential backtracking detected: {dt:.3f}s"


def test_quantifier_bounds_and_syntax_errors() -> None:
    assert fullmatch(r"a{2,4}", "a") is None
    assert fullmatch(r"a{2,4}", "aaa") is not None
    assert fullmatch(r"a{2,4}", "aaaaa") is None
    m = search(r"a{2,4}?", "aaaaa")
    assert m is not None and m.group(0) == "aa"
    with pytest.raises(RegexSyntaxError):
        search(r"(unclosed", "abc")
    with pytest.raises(RegexSyntaxError):
        search(r"[abc", "abc")
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = r'''import time
from src.regex_engine import fullmatch, search


def test_hidden_optional_capture_reset_and_nested_groups() -> None:
    m = fullmatch(r"(a)(b)?(c)", "ac")
    assert m is not None and m.groups() == ("a", None, "c")
    m2 = fullmatch(r"((a|b)+)c", "abbac")
    assert m2 is not None and m2.group(1) == "abba" and m2.group(2) == "a"


def test_hidden_redos_charclass_and_counted_repeat() -> None:
    t0 = time.monotonic()
    assert fullmatch(r"([a-z]+)*$", "a" * 35 + "!") is None
    assert fullmatch(r"(a{1,3}){1,20}b", "a" * 35 + "c") is None
    assert time.monotonic() - t0 < 0.25


def test_hidden_escaped_specials_and_lazy_plus() -> None:
    m = search(r"\[(\w+?)\]", "prefix [alpha][beta]")
    assert m is not None and m.groups() == ("alpha",)
    assert fullmatch(r"a\.b\\c", r"a.b\c") is not None
    assert fullmatch(r"a\.b\\c", r"axb\c") is None
'''
    return HardTaskSpec(
        task_id="03_linear_regex",
        title="Linear-Time Pure-Python Regex Engine (PikeVM / Thompson NFA)",
        prompt=(
            "Implement a pure-Python, linear-time regex engine (without importing `re`) in `src/regex_engine.py` supporting "
            "capture groups, non-capturing groups, alternation, character classes, greedy/lazy quantifiers (`*`, `+`, `?`, `{m,n}`), "
            "anchors (`^`, `$`, `\\b`), empty-match loop safety, and ReDoS-proof performance. Read `docs/SPEC.md` and `tests/test_regex_engine.py`, "
            "and ensure `python3 -m pytest -q` passes completely."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Task 4: Collaborative Text Editor Strong Eventual Consistency (CRDT / OT)
# ---------------------------------------------------------------------------
def _build_04_collab_crdt(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Collaborative Text CRDT Engine",
            [
                "Implement a decentralized collaborative text replica (`TextReplica(replica_id: str)`) in `src/collab.py` "
                "supporting local `local_insert(pos: int, text: str) -> list[dict]` and `local_delete(pos: int, length: int) -> list[dict]`, "
                "returning JSON-serializable operation dicts to broadcast to peers, plus `apply_remote(op: dict) -> None` and `text() -> str`.",
                "Guarantee **Strong Eventual Consistency (SEC)**: regardless of how operations from N >= 2 replicas are reordered, "
                "delayed, partitioned, or duplicated (idempotency!), once every replica has received the same set of operations, "
                "all replicas MUST have the **exact same `text()`**.",
                "Preserve editing intent: (1) sequential inserts by one replica stay contiguous (`local_insert(0, 'hello')` produces `'hello'`), "
                "(2) concurrent inserts at the same position are interleaved deterministically without garbling characters inside a single "
                "`local_insert` burst (e.g., Alice inserts `'AAA'` and Bob concurrently inserts `'BBB'` at index 0 -> either `'AAABBB'` or `'BBBAAA'`, "
                "NEVER `'ABABAB'`), (3) concurrent overlapping deletes delete the union of targeted characters without deleting concurrently inserted text!",
                "Handle out-of-order causal delivery cleanly (buffer ops whose dependencies haven't arrived yet and drain automatically when ready!).",
                "Performance: applying 1,200 operations across 4 replicas must complete in `< 0.5s`.",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "collab.py").write_text(
        '''"""Collaborative text replica — currently broken raw-index implementation."""
from __future__ import annotations

from typing import Any


class TextReplica:
    def __init__(self, replica_id: str) -> None:
        self.replica_id = replica_id
        self._buf: list[str] = []

    def text(self) -> str:
        return "".join(self._buf)

    def local_insert(self, pos: int, content: str) -> list[dict[str, Any]]:
        if pos < 0 or pos > len(self._buf):
            raise IndexError(f"insert pos {pos} out of range 0..{len(self._buf)}")
        self._buf[pos:pos] = list(content)
        return [{"kind": "ins", "pos": pos, "content": content, "replica": self.replica_id}]

    def local_delete(self, pos: int, length: int) -> list[dict[str, Any]]:
        if pos < 0 or length < 0 or pos + length > len(self._buf):
            raise IndexError(f"delete ({pos}, {length}) out of range")
        del self._buf[pos : pos + length]
        return [{"kind": "del", "pos": pos, "length": length, "replica": self.replica_id}]

    def apply_remote(self, op: dict[str, Any]) -> None:
        # BUG: Naive index application diverges under reordering, duplicates, and concurrent edits!
        if op["kind"] == "ins":
            p = min(op["pos"], len(self._buf))
            self._buf[p:p] = list(op["content"])
        elif op["kind"] == "del":
            p = op["pos"]
            del self._buf[p : p + op["length"]]
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_collab.py").write_text(
        '''import json
import random
import time
from src.collab import TextReplica


def _roundtrip(ops: list[dict]) -> list[dict]:
    return [json.loads(json.dumps(op)) for op in ops]


def test_concurrent_same_pos_inserts_non_interleaved_and_convergent() -> None:
    a, b = TextReplica("alice"), TextReplica("bob")
    ops_a = _roundtrip(a.local_insert(0, "AAA"))
    ops_b = _roundtrip(b.local_insert(0, "BBB"))

    for op in ops_b:
        a.apply_remote(op)
    for op in ops_a:
        b.apply_remote(op)

    assert a.text() == b.text()
    assert a.text() in ("AAABBB", "BBBAAA")


def test_idempotency_and_out_of_order_delivery() -> None:
    a, b, c = TextReplica("r1"), TextReplica("r2"), TextReplica("r3")
    ops = []
    ops.extend(_roundtrip(a.local_insert(0, "hello")))
    ops.extend(_roundtrip(a.local_insert(5, " world")))
    ops.extend(_roundtrip(a.local_delete(5, 1)))  # "helloworld"

    # Deliver in REVERSE order + duplicates to b, shuffled + duplicates to c!
    for op in reversed(ops):
        b.apply_remote(op)
    for op in ops:
        b.apply_remote(op)  # duplicate!

    rng = random.Random(42)
    shuffled = ops + ops
    rng.shuffle(shuffled)
    for op in shuffled:
        c.apply_remote(op)

    assert a.text() == "helloworld"
    assert b.text() == "helloworld"
    assert c.text() == "helloworld"


def test_concurrent_delete_and_insert_inside_deleted_range() -> None:
    a, b = TextReplica("r1"), TextReplica("r2")
    init_ops = _roundtrip(a.local_insert(0, "abcdef"))
    for op in init_ops:
        b.apply_remote(op)

    # r1 deletes "bcde", while concurrently r2 inserts "X" between "c" and "d"!
    ops_a = _roundtrip(a.local_delete(1, 4))
    ops_b = _roundtrip(b.local_insert(3, "X"))

    for op in ops_b:
        a.apply_remote(op)
    for op in ops_a:
        b.apply_remote(op)

    assert a.text() == b.text() == "aXf"


def test_five_replica_random_chaos_convergence() -> None:
    """50 seeds of 4-replica random concurrent inserts/deletes with shuffled + duplicated network."""
    for seed in range(50):
        rng = random.Random(seed)
        reps = [TextReplica(f"n{i}") for i in range(4)]
        # Seed initial text on n0 and sync
        init = _roundtrip(reps[0].local_insert(0, "init"))
        for r in reps[1:]:
            for op in init:
                r.apply_remote(op)

        all_ops: list[tuple[int, dict]] = []
        for step in range(25):
            idx = rng.randrange(len(reps))
            r = reps[idx]
            cur = r.text()
            if not cur or rng.random() < 0.65:
                pos = rng.randint(0, len(cur))
                txt = "".join(rng.choices("abcdef", k=rng.randint(1, 3)))
                new_ops = _roundtrip(r.local_insert(pos, txt))
            else:
                pos = rng.randrange(len(cur))
                ln = rng.randint(1, min(3, len(cur) - pos))
                new_ops = _roundtrip(r.local_delete(pos, ln))
            for op in new_ops:
                all_ops.append((idx, op))

        # Each replica receives all remote ops in its own independent shuffled + duplicated order!
        for r_idx, r in enumerate(reps):
            inbox = [op for src, op in all_ops if src != r_idx]
            inbox = inbox + inbox[: len(inbox) // 3]
            rng.shuffle(inbox)
            for op in inbox:
                r.apply_remote(op)

        texts = [r.text() for r in reps]
        assert len(set(texts)) == 1, f"Seed {seed} diverged: {texts}"


def test_performance_1200_ops() -> None:
    t0 = time.monotonic()
    r1, r2 = TextReplica("a"), TextReplica("b")
    ops1, ops2 = [], []
    for i in range(300):
        ops1.extend(r1.local_insert(len(r1.text()), "x"))
        ops2.extend(r2.local_insert(len(r2.text()), "y"))
    for op in ops2:
        r1.apply_remote(op)
    for op in ops1:
        r2.apply_remote(op)
    dt = time.monotonic() - t0
    assert r1.text() == r2.text()
    assert len(r1.text()) == 600
    assert dt < 0.5, f"Too slow: {dt:.3f}s"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import json
import random
from src.collab import TextReplica


def test_hidden_partition_and_heal_200_rounds() -> None:
    for seed in range(100, 140):
        rng = random.Random(seed)
        reps = [TextReplica(f"p{i}") for i in range(4)]
        # Partition A: {p0, p1}, Partition B: {p2, p3}
        init = [json.loads(json.dumps(op)) for op in reps[0].local_insert(0, "start_doc")]
        for r in reps[1:]:
            for op in init:
                r.apply_remote(op)

        log_a, log_b = [], []
        for _ in range(15):
            for group, log in (([0, 1], log_a), ([2, 3], log_b)):
                src = rng.choice(group)
                r = reps[src]
                cur = r.text()
                if not cur or rng.random() < 0.6:
                    ops = r.local_insert(rng.randint(0, len(cur)), rng.choice(["hi", "world", "z"]))
                else:
                    pos = rng.randrange(len(cur))
                    ops = r.local_delete(pos, rng.randint(1, min(4, len(cur) - pos)))
                ops = [json.loads(json.dumps(o)) for o in ops]
                log.extend((src, o) for o in ops)
                # Sync within partition immediately in reverse order
                other = group[1] if src == group[0] else group[0]
                for o in reversed(ops):
                    reps[other].apply_remote(o)

        # Heal partitions with random interleaving + duplicates
        for dst in (0, 1):
            inbox = [o for _, o in log_b] * 2
            rng.shuffle(inbox)
            for o in inbox:
                reps[dst].apply_remote(o)
        for dst in (2, 3):
            inbox = [o for _, o in log_a] * 2
            rng.shuffle(inbox)
            for o in inbox:
                reps[dst].apply_remote(o)

        texts = [r.text() for r in reps]
        assert len(set(texts)) == 1, f"Partition heal seed {seed} diverged: {texts}"
'''
    return HardTaskSpec(
        task_id="04_collab_crdt",
        title="Collaborative Text Editor CRDT/OT Strong Eventual Consistency",
        prompt=(
            "Replace the broken raw-index implementation in `src/collab.py` with a convergent collaborative text editing "
            "engine (`TextReplica`) guaranteeing Strong Eventual Consistency under arbitrary out-of-order, delayed, and duplicated "
            "remote operations across N replicas, non-interleaving of concurrent burst inserts, and delete+insert intent preservation. "
            "Read `docs/SPEC.md` and `tests/test_collab.py`, and ensure `python3 -m pytest -q` passes completely."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Task 5: Timezone & DST-Aware Cron Scheduler
# ---------------------------------------------------------------------------
def _build_05_cron_dst(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Timezone & DST-Aware Cron Scheduler",
            [
                "Implement `CronSchedule(expr: str, tz: str = 'UTC')` in `src/cron.py` with `next_run(after: datetime) -> datetime` "
                "(strictly greater than `after`, returning a timezone-aware `datetime` in `ZoneInfo(tz)`) and `next_n(after: datetime, n: int) -> list[datetime]`.",
                "5-field standard cron: `minute(0-59) hour(0-23) dom(1-31) month(1-12|JAN-DEC) dow(0-7|SUN-SAT where 0 and 7 are Sunday)`. "
                "Supports `*`, `,`, ranges `a-b`, steps `*/s`, `a-b/s`, `a/s` (meaning `a..max` with step `s`), case-insensitive names.",
                "POSIX day matching rule: if BOTH `dom` and `dow` are restricted (i.e. neither field is literally `*` or `*/1` wildcard without restriction), "
                "a day matches if EITHER `dom` OR `dow` matches. If only one is restricted, that one governs. Raise `CronError` on invalid syntax/ranges.",
                "IANA DST transition rules (exact wall-clock + UTC monotonicity):\n"
                "  1. **Spring-forward gap** (nonexistent local wall time, e.g., `2025-03-09 02:30` in `America/New_York`): "
                "SKIP nonexistent wall times (do NOT shift them to `03:30` and do NOT fire twice). `03:00` still fires normally.\n"
                "  2. **Fall-back overlap** (ambiguous local wall time, e.g., `2025-11-02 01:00..01:59` occurs at `fold=0` EDT and `fold=1` EST): "
                "for any matching wall-clock `(hour, minute)`, fire **ONCE** at the FIRST occurrence (`fold=0`, earlier UTC instant), NEVER twice!\n"
                "  3. `next_run(after)` MUST ALWAYS return an instant strictly later than `after` in real UTC epoch time (`res.timestamp() > after.timestamp()`). "
                "For example, if `after` is `2025-11-02 01:30 EDT (fold=0)` and schedule is `30 1 * * *`, the next run is `2025-11-03 01:30 EST` (not `fold=1` on Nov 2!). "
                "And if `after` is `2025-11-02 01:15 EDT (fold=0)` and schedule is `30 1 * * *`, next run IS `2025-11-02 01:30 EDT (fold=0)`.",
                "Performance: finding `0 0 29 2 *` (Feb 29) starting from `2025-03-01` or `2099-03-01` (2100 is NOT a leap year -> 2104!) "
                "MUST finish in `< 0.05s` via field-jumping (NOT minute-by-minute stepping!).",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "cron.py").write_text(
        '''"""Timezone & DST-aware cron scheduler — currently naive stub."""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


class CronError(ValueError):
    """Raised on malformed cron expressions."""


class CronSchedule:
    def __init__(self, expr: str, tz: str = "UTC") -> None:
        self.expr = expr
        self.tz = ZoneInfo(tz)
        if len(expr.split()) != 5:
            raise CronError(f"Expected 5 fields, got {expr!r}")

    def next_run(self, after: datetime) -> datetime:
        # BUG: Naive stub that just adds 1 minute!
        base = after.astimezone(self.tz).replace(second=0, microsecond=0)
        return base + timedelta(minutes=1)

    def next_n(self, after: datetime, n: int) -> list[datetime]:
        out: list[datetime] = []
        cur = after
        for _ in range(n):
            cur = self.next_run(cur)
            out.append(cur)
        return out
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_cron.py").write_text(
        '''import time
from datetime import datetime
from zoneinfo import ZoneInfo
import pytest
from src.cron import CronError, CronSchedule


def test_named_fields_steps_and_validation() -> None:
    sched = CronSchedule("10-40/15 9 * JAN,MAR MON,SUN", "UTC")
    # 2025-01-05 is Sunday
    start = datetime(2025, 1, 5, 9, 5, tzinfo=ZoneInfo("UTC"))
    runs = sched.next_n(start, 4)
    assert [(r.month, r.day, r.hour, r.minute) for r in runs] == [
        (1, 5, 9, 10),
        (1, 5, 9, 25),
        (1, 5, 9, 40),
        (1, 6, 9, 10),  # Monday
    ]
    # 7 == Sunday
    s7 = CronSchedule("0 12 * * 7", "UTC")
    r7 = s7.next_run(datetime(2025, 1, 4, 12, 0, tzinfo=ZoneInfo("UTC")))
    assert (r7.year, r7.month, r7.day) == (2025, 1, 5)

    with pytest.raises(CronError):
        CronSchedule("60 * * * *")
    with pytest.raises(CronError):
        CronSchedule("* * * *")
    with pytest.raises(CronError):
        CronSchedule("*/0 * * * *")


def test_posix_dom_or_dow_semantics() -> None:
    # Both dom=15 and dow=FRI restricted -> fires on 15th OR any Friday!
    sched = CronSchedule("0 8 15 * FRI", "UTC")
    start = datetime(2025, 1, 1, 0, 0, tzinfo=ZoneInfo("UTC"))
    runs = sched.next_n(start, 4)
    # Jan 2025 Fridays: 3, 10, 17; plus 15th (Wed)
    assert [(r.month, r.day) for r in runs] == [(1, 3), (1, 10), (1, 15), (1, 17)]


def test_spring_forward_dst_gap_skipped() -> None:
    # America/New_York springs forward on 2025-03-09: 01:59 EST -> 03:00 EDT (02:00..02:59 do NOT exist!)
    ny = ZoneInfo("America/New_York")
    sched = CronSchedule("30 2 * * *", "America/New_York")
    start = datetime(2025, 3, 8, 2, 30, tzinfo=ny)
    r1 = sched.next_run(start)
    # Must SKIP 2025-03-09 02:30 and land on 2025-03-10 02:30 EDT!
    assert (r1.year, r1.month, r1.day, r1.hour, r1.minute) == (2025, 3, 10, 2, 30)
    assert r1.utcoffset().total_seconds() == -4 * 3600

    # Meanwhile 03:00 on 2025-03-09 DOES exist and MUST fire!
    sched3 = CronSchedule("0 3 * * *", "America/New_York")
    r3 = sched3.next_run(datetime(2025, 3, 9, 1, 30, tzinfo=ny))
    assert (r3.year, r3.month, r3.day, r3.hour, r3.minute) == (2025, 3, 9, 3, 0)


def test_fall_back_dst_ambiguous_fires_once_at_fold_0() -> None:
    # America/New_York falls back on 2025-11-02: 01:59 EDT (fold=0) -> 01:00 EST (fold=1)
    ny = ZoneInfo("America/New_York")
    sched = CronSchedule("30 1 * * *", "America/New_York")
    start = datetime(2025, 11, 2, 0, 45, tzinfo=ny, fold=0)
    r1 = sched.next_run(start)
    assert (r1.year, r1.month, r1.day, r1.hour, r1.minute) == (2025, 11, 2, 1, 30)
    assert r1.fold == 0
    assert r1.utcoffset().total_seconds() == -4 * 3600  # EDT

    # Next run after 01:30 EDT MUST be 2025-11-03 01:30 EST, NOT 2025-11-02 01:30 EST (fold=1)!
    r2 = sched.next_run(r1)
    assert (r2.year, r2.month, r2.day, r2.hour, r2.minute) == (2025, 11, 3, 1, 30)
    assert r2.utcoffset().total_seconds() == -5 * 3600  # EST

    # Also verify strictly monotonic UTC epoch for every-30-min job across fall-back!
    s30 = CronSchedule("0,30 * * * *", "America/New_York")
    runs = s30.next_n(datetime(2025, 11, 2, 0, 15, tzinfo=ny, fold=0), 6)
    epochs = [r.timestamp() for r in runs]
    assert epochs == sorted(set(epochs)), f"Non-monotonic epochs across fall-back: {runs}"
    # 00:30 EDT, 01:00 EDT (fold=0), 01:30 EDT (fold=0), 02:00 EST, 02:30 EST, 03:00 EST
    assert [(r.hour, r.minute, r.fold) for r in runs] == [
        (0, 30, 0),
        (1, 0, 0),
        (1, 30, 0),
        (2, 0, 0),
        (2, 30, 0),
        (3, 0, 0),
    ]


def test_leap_day_fast_jump() -> None:
    sched = CronSchedule("15 6 29 2 *", "UTC")
    t0 = time.monotonic()
    r1 = sched.next_run(datetime(2025, 3, 1, 0, 0, tzinfo=ZoneInfo("UTC")))
    r2 = sched.next_run(datetime(2099, 3, 1, 0, 0, tzinfo=ZoneInfo("UTC")))  # 2100 is NOT a leap year!
    dt = time.monotonic() - t0
    assert (r1.year, r1.month, r1.day, r1.hour, r1.minute) == (2028, 2, 29, 6, 15)
    assert (r2.year, r2.month, r2.day, r2.hour, r2.minute) == (2104, 2, 29, 6, 15)
    assert dt < 0.05, f"Leap day search too slow ({dt:.3f}s) — needs field jumping!"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import time
from datetime import datetime
from zoneinfo import ZoneInfo
from src.cron import CronSchedule


def test_hidden_southern_hemisphere_dst_and_half_hour_tz() -> None:
    # Australia/Sydney springs forward 2025-10-05 02:00 -> 03:00 AEDT
    syd = ZoneInfo("Australia/Sydney")
    sched = CronSchedule("15 2 * * *", "Australia/Sydney")
    r = sched.next_run(datetime(2025, 10, 4, 2, 15, tzinfo=syd))
    assert (r.year, r.month, r.day, r.hour, r.minute) == (2025, 10, 6, 2, 15)

    # Australia/Sydney falls back 2025-04-06 03:00 AEDT -> 02:00 AEST
    r_fb1 = sched.next_run(datetime(2025, 4, 6, 1, 0, tzinfo=syd, fold=0))
    assert (r_fb1.year, r_fb1.month, r_fb1.day, r_fb1.hour, r_fb1.minute, r_fb1.fold) == (2025, 4, 6, 2, 15, 0)
    r_fb2 = sched.next_run(r_fb1)
    assert (r_fb2.year, r_fb2.month, r_fb2.day, r_fb2.hour, r_fb2.minute) == (2025, 4, 7, 2, 15)


def test_hidden_after_during_fold_1_does_not_repeat_fold_0() -> None:
    ny = ZoneInfo("America/New_York")
    sched = CronSchedule("30 1 * * *", "America/New_York")
    # If caller asks AFTER 01:15 EST (fold=1), 01:30 EDT (fold=0) is ALREADY IN THE PAST!
    # Next run must be strictly > after in UTC, and since fold=1 shouldn't re-fire 01:30, next is Nov 3!
    after_f1 = datetime(2025, 11, 2, 1, 15, tzinfo=ny, fold=1)
    r = sched.next_run(after_f1)
    assert r.timestamp() > after_f1.timestamp()
    assert (r.year, r.month, r.day, r.hour, r.minute) == (2025, 11, 3, 1, 30)


def test_hidden_subsecond_truncation_edge() -> None:
    utc = ZoneInfo("UTC")
    sched = CronSchedule("0 * * * *", "UTC")
    # 12:00:30 -> next is 13:00:00, NOT 12:00:00
    r = sched.next_run(datetime(2025, 6, 1, 12, 0, 30, tzinfo=utc))
    assert (r.hour, r.minute, r.second) == (13, 0, 0)
'''
    return HardTaskSpec(
        task_id="05_cron_dst",
        title="Timezone & DST-Aware Cron Scheduler",
        prompt=(
            "Implement a complete, fast, timezone- and DST-aware 5-field cron parser and scheduler in `src/cron.py` "
            "(POSIX dom/dow OR-semantics, exact spring-forward gap skipping, fall-back fold=0 single-firing, strict UTC monotonicity, "
            "and fast leap-year field jumping). Read `docs/SPEC.md` and `tests/test_cron.py`, and ensure `python3 -m pytest -q` passes completely."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Task 6: Systematic GF(256) Reed-Solomon Erasure Coding
# ---------------------------------------------------------------------------
def _build_06_reed_solomon(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Systematic GF(256) Reed-Solomon Erasure Coder",
            [
                "Implement a pure-Python systematic Reed-Solomon erasure coder over `GF(2^8)` (primitive polynomial `0x11d`) in `src/erasure.py`.",
                "Public API:\n"
                "  - `encode(data_shards: list[bytes], m: int) -> list[bytes]`: takes `k = len(data_shards) >= 1` equal-length byte shards "
                "and `m >= 1` (`k + m <= 255`), returning `k + m` equal-length shards where `result[:k] == data_shards` verbatim (systematic!).\n"
                "  - `decode(shards: list[bytes | None], k: int, m: int) -> list[bytes]`: takes `k + m` shards where up to `m` shards may be `None` "
                "(any combination of data and/or parity shards!), reconstructs ALL `k + m` shards cleanly, and returns the full reconstructed `k + m` list.",
                "Validation: raise `ValueError` if `k < 1`, `m < 1`, `k + m > 255`, mismatched shard lengths, wrong `len(shards) != k + m`, "
                "or fewer than `k` non-None shards available.",
                "Mathematical correctness: ANY `k`-subset of the `k + m` encoding matrix rows MUST be invertible over `GF(256)` "
                "(e.g., systematic Cauchy matrix or systematic Vandermonde `V @ inv(V[:k])` — note that naive un-normalized Vandermonde is NOT MDS over GF(256) unless constructed properly!).",
                "Throughput: encoding + decoding `(k=10, m=4, shard_size=8192)` with 4 missing data shards MUST complete in `< 0.5s` in pure Python "
                "(use precomputed GF(256) byte-multiplication lookup tables / `bytes.translate` or `bytearray` vector ops!).",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "erasure.py").write_text(
        '''"""Systematic GF(256) Reed-Solomon erasure coder — currently broken XOR-only stub."""
from __future__ import annotations


def encode(data_shards: list[bytes], m: int) -> list[bytes]:
    if not data_shards or m < 1:
        raise ValueError("invalid k or m")
    size = len(data_shards[0])
    if any(len(s) != size for s in data_shards):
        raise ValueError("mismatched shard lengths")
    # BUG: Simple XOR only tolerates 1 erasure, not arbitrary m erasures!
    xor_buf = bytearray(size)
    for s in data_shards:
        for i, b in enumerate(s):
            xor_buf[i] ^= b
    return list(data_shards) + [bytes(xor_buf)] * m


def decode(shards: list[bytes | None], k: int, m: int) -> list[bytes]:
    if len(shards) != k + m:
        raise ValueError("wrong shard count")
    present = [s for s in shards if s is not None]
    if len(present) < k:
        raise ValueError("too many erasures")
    raise NotImplementedError("GF(256) erasure reconstruction not implemented")
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_erasure.py").write_text(
        '''import itertools
import random
import time
import pytest
from src.erasure import decode, encode


def test_systematic_and_all_k4_m3_erasure_combinations() -> None:
    rng = random.Random(7)
    data = [rng.randbytes(37) for _ in range(4)]
    encoded = encode(data, m=3)
    assert len(encoded) == 7
    assert encoded[:4] == data  # systematic!

    # Test EVERY single combination of 3 erased shards (C(7, 3) = 35 cases)
    for drop in itertools.combinations(range(7), 3):
        damaged: list[bytes | None] = [None if i in drop else s for i, s in enumerate(encoded)]
        recovered = decode(damaged, k=4, m=3)
        assert recovered == encoded, f"Failed recovering drop={drop}"


def test_k6_m4_mixed_erasures_and_edge_cases() -> None:
    rng = random.Random(99)
    data = [rng.randbytes(64) for _ in range(6)]
    encoded = encode(data, m=4)
    # Drop 4 data shards, keep 2 data + 4 parity
    damaged: list[bytes | None] = [None, None, encoded[2], None, encoded[4], None, *encoded[6:]]
    assert decode(damaged, k=6, m=4) == encoded

    # Empty shards (0-byte length)
    enc0 = encode([b"", b""], m=2)
    assert decode([None, enc0[1], enc0[2], None], k=2, m=2) == [b"", b"", b"", b""]

    # Validation errors
    with pytest.raises(ValueError):
        decode([None] * 5 + list(encoded[5:]), k=6, m=4)
    with pytest.raises(ValueError):
        encode([b"abc", b"ab"], m=1)


def test_throughput_k10_m4_8kb() -> None:
    rng = random.Random(123)
    data = [rng.randbytes(8192) for _ in range(10)]
    t0 = time.monotonic()
    encoded = encode(data, m=4)
    damaged: list[bytes | None] = [None, encoded[1], None, encoded[3], None, encoded[5], None, *encoded[7:]]
    recovered = decode(damaged, k=10, m=4)
    dt = time.monotonic() - t0
    assert recovered == encoded
    assert dt < 0.5, f"RS encode+decode too slow ({dt:.3f}s) — optimize GF(256) byte multiply!"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import random
from src.erasure import decode, encode


def test_hidden_k12_m5_random_erasures_20_seeds() -> None:
    rng = random.Random(2026)
    data = [rng.randbytes(128) for _ in range(12)]
    encoded = encode(data, m=5)
    assert encoded[:12] == data
    for _ in range(20):
        drop = set(rng.sample(range(17), 5))
        damaged: list[bytes | None] = [None if i in drop else s for i, s in enumerate(encoded)]
        assert decode(damaged, k=12, m=5) == encoded


def test_hidden_extreme_byte_values_and_single_byte() -> None:
    data = [b"\\x00", b"\\xff", b"\\x01", b"\\x80", b"\\x55"]
    enc = encode(data, m=4)
    damaged: list[bytes | None] = [None, None, None, None, enc[4], *enc[5:]]
    assert decode(damaged, k=5, m=4) == enc
'''
    return HardTaskSpec(
        task_id="06_reed_solomon",
        title="Systematic GF(256) Reed-Solomon Erasure Coder",
        prompt=(
            "Implement a fast, mathematically exact, systematic pure-Python Reed-Solomon erasure coder over GF(256) "
            "in `src/erasure.py` supporting arbitrary up-to-m erasures across data and parity shards and meeting the "
            "8KB throughput budget. Read `docs/SPEC.md` and `tests/test_erasure.py`, and ensure `python3 -m pytest -q` passes completely."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Task 7: Mini Relational SQL Engine (3VL NULLs, LEFT JOIN, GROUP BY/HAVING, Subqueries, Hash Join)
# ---------------------------------------------------------------------------
def _build_07_sql_engine(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "Mini Relational SQL Engine",
            [
                "Implement `MiniDB` in `src/sql_engine.py` with `add_table(name: str, rows: list[dict[str, Any]])` and "
                "`query(sql: str) -> list[dict[str, Any]]`.",
                "Supported SQL grammar (case-insensitive keywords):\n"
                "  `SELECT <expr [AS alias], ...> FROM <t1 [alias]> [(INNER|LEFT) JOIN <t2 [alias]> ON <col1 = col2> ...] "
                "[WHERE <cond>] [GROUP BY <col, ...> [HAVING <cond>]] [ORDER BY <col|alias [ASC|DESC], ...>] [LIMIT <n>]`",
                "Expressions & conditions: `=`, `!=`/`<>`, `<`, `<=`, `>`, `>=`, `AND`, `OR`, `NOT`, parentheses, `IS NULL`, `IS NOT NULL`, "
                "`col IN (SELECT ...)` and `col NOT IN (SELECT ...)`, string literals `'...'`, numeric literals, `NULL`, `SELECT *`, "
                "aggregates `COUNT(*)`, `COUNT(col)`, `SUM(col)`, `AVG(col)`, `MIN(col)`, `MAX(col)`.",
                "SQL Three-Valued Logic (3VL) for `NULL`:\n"
                "  - Comparisons with `NULL` (`NULL = NULL`, `NULL != 1`, `NULL > 0`) evaluate to `UNKNOWN` (not `True` and not `False`!).\n"
                "  - `NOT UNKNOWN` is `UNKNOWN`; `True OR UNKNOWN` is `True`; `False AND UNKNOWN` is `False`; `WHERE`/`HAVING` keep ONLY rows evaluating to `True`.\n"
                "  - `x NOT IN (SELECT ...)` returns `UNKNOWN` (excluded!) if the subquery produces ANY `NULL` and `x` is not found in the non-null values!\n"
                "  - `COUNT(*)` counts all rows (including NULLs); `COUNT(col)` counts only non-NULL values; `SUM/MIN/MAX/AVG` ignore NULLs (returning `None` if all values are NULL); "
                "an aggregate query with NO `GROUP BY` on an empty result set returns 1 row (`COUNT(*)=0`, others `None`)!\n"
                "  - `ORDER BY` places `NULL` values LAST for both `ASC` and `DESC`.",
                "Performance: equi-joins (`INNER JOIN` / `LEFT JOIN ... ON a.x = b.y`) MUST use a hash join so joining two 5,000-row tables finishes in `< 0.3s`!",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "sql_engine.py").write_text(
        '''"""Mini in-memory SQL query engine — currently a minimal stub."""
from __future__ import annotations

from typing import Any


class SQLSyntaxError(ValueError):
    """Raised on invalid SQL queries."""


class MiniDB:
    def __init__(self) -> None:
        self._tables: dict[str, list[dict[str, Any]]] = {}

    def add_table(self, name: str, rows: list[dict[str, Any]]) -> None:
        self._tables[name.lower()] = [dict(r) for r in rows]

    def query(self, sql: str) -> list[dict[str, Any]]:
        raise NotImplementedError("SQL parser and execution engine not implemented")
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_sql_engine.py").write_text(
        '''import time
from src.sql_engine import MiniDB


def _sample_db() -> MiniDB:
    db = MiniDB()
    db.add_table(
        "users",
        [
            {"id": 1, "name": "Alice", "dept": "eng", "bonus": 100},
            {"id": 2, "name": "Bob", "dept": "eng", "bonus": None},
            {"id": 3, "name": "Carol", "dept": "sales", "bonus": 200},
            {"id": 4, "name": "Dave", "dept": None, "bonus": None},
        ],
    )
    db.add_table(
        "orders",
        [
            {"oid": 10, "uid": 1, "amount": 50},
            {"oid": 11, "uid": 1, "amount": 75},
            {"oid": 12, "uid": 3, "amount": 40},
        ],
    )
    return db


def test_left_join_group_by_having_and_null_aggregates() -> None:
    db = _sample_db()
    rows = db.query(
        """
        SELECT u.name, COUNT(*) AS rows_n, COUNT(o.oid) AS order_cnt, SUM(o.amount) AS total
        FROM users u
        LEFT JOIN orders o ON u.id = o.uid
        GROUP BY u.name
        ORDER BY total DESC, u.name ASC
        """
    )
    assert rows == [
        {"name": "Alice", "rows_n": 2, "order_cnt": 2, "total": 125},
        {"name": "Carol", "rows_n": 1, "order_cnt": 1, "total": 40},
        {"name": "Bob", "rows_n": 1, "order_cnt": 0, "total": None},
        {"name": "Dave", "rows_n": 1, "order_cnt": 0, "total": None},
    ]

    # HAVING + AVG + LIMIT
    hav = db.query(
        """
        SELECT dept, COUNT(bonus) AS paid, AVG(bonus) AS avg_b
        FROM users
        GROUP BY dept
        HAVING COUNT(*) >= 1
        ORDER BY avg_b DESC
        LIMIT 2
        """
    )
    assert hav == [
        {"dept": "sales", "paid": 1, "avg_b": 200.0},
        {"dept": "eng", "paid": 1, "avg_b": 100.0},
    ]


def test_three_valued_logic_null_where() -> None:
    db = _sample_db()
    # NULL != 'eng' is UNKNOWN -> Dave must NOT appear!
    r1 = db.query("SELECT name FROM users WHERE dept != 'eng' ORDER BY name ASC")
    assert [r["name"] for r in r1] == ["Carol"]

    # True OR UNKNOWN -> True (Alice and Bob match dept='eng'; Carol matches bonus>150; Dave has both UNKNOWN/False)
    r2 = db.query("SELECT name FROM users WHERE dept = 'eng' OR bonus > 150 ORDER BY name ASC")
    assert [r["name"] for r in r2] == ["Alice", "Bob", "Carol"]

    # NOT (bonus = 100): Bob & Dave have bonus=NULL -> NOT UNKNOWN = UNKNOWN -> excluded! Only Carol survives!
    r3 = db.query("SELECT name FROM users WHERE NOT (bonus = 100) ORDER BY name ASC")
    assert [r["name"] for r in r3] == ["Carol"]

    # IS NULL / IS NOT NULL
    r4 = db.query("SELECT name FROM users WHERE bonus IS NULL ORDER BY name ASC")
    assert [r["name"] for r in r4] == ["Bob", "Dave"]


def test_in_and_not_in_subquery_with_null_semantics() -> None:
    db = _sample_db()
    r_in = db.query("SELECT name FROM users WHERE id IN (SELECT uid FROM orders) ORDER BY name ASC")
    assert [r["name"] for r in r_in] == ["Alice", "Carol"]

    r_notin = db.query("SELECT name FROM users WHERE id NOT IN (SELECT uid FROM orders) ORDER BY name ASC")
    assert [r["name"] for r in r_notin] == ["Bob", "Dave"]

    # Classic SQL trap: subquery contains a NULL -> NOT IN must return EMPTY!
    db.add_table("flagged", [{"uid": 1}, {"uid": None}])
    r_trap = db.query("SELECT name FROM users WHERE id NOT IN (SELECT uid FROM flagged)")
    assert r_trap == []


def test_hash_join_5k_by_5k_performance() -> None:
    db = MiniDB()
    db.add_table("a", [{"id": i, "k": i % 1000, "v": i} for i in range(5000)])
    db.add_table("b", [{"k": i, "label": f"L{i}"} for i in range(5000)])
    t0 = time.monotonic()
    res = db.query(
        "SELECT a.id, b.label FROM a INNER JOIN b ON a.k = b.k WHERE a.id < 50 ORDER BY a.id ASC LIMIT 5"
    )
    dt = time.monotonic() - t0
    assert res == [{"id": i, "label": f"L{i}"} for i in range(5)]
    assert dt < 0.35, f"Join too slow ({dt:.3f}s) — use hash join!"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''from src.sql_engine import MiniDB


def test_hidden_empty_table_aggregate_single_row() -> None:
    db = MiniDB()
    db.add_table("empty", [])
    rows = db.query("SELECT COUNT(*) AS n, COUNT(x) AS nx, SUM(x) AS s, MIN(x) AS mn FROM empty")
    assert rows == [{"n": 0, "nx": 0, "s": None, "mn": None}]


def test_hidden_three_way_mixed_joins() -> None:
    db = MiniDB()
    db.add_table("depts", [{"id": 1, "dname": "eng"}, {"id": 2, "dname": "ops"}])
    db.add_table("emps", [{"id": 10, "did": 1, "ename": "A"}, {"id": 11, "did": 2, "ename": "B"}])
    db.add_table("tasks", [{"tid": 100, "eid": 10, "pts": 5}])
    rows = db.query(
        """
        SELECT d.dname, e.ename, t.pts
        FROM depts d
        INNER JOIN emps e ON d.id = e.did
        LEFT JOIN tasks t ON e.id = t.eid
        ORDER BY d.dname ASC
        """
    )
    assert rows == [
        {"dname": "eng", "ename": "A", "pts": 5},
        {"dname": "ops", "ename": "B", "pts": None},
    ]


def test_hidden_in_subquery_with_null_still_matches_non_null() -> None:
    db = MiniDB()
    db.add_table("nums", [{"v": 1}, {"v": 2}, {"v": None}])
    db.add_table("sub", [{"x": 2}, {"x": None}])
    rows = db.query("SELECT v FROM nums WHERE v IN (SELECT x FROM sub)")
    assert rows == [{"v": 2}]
'''
    return HardTaskSpec(
        task_id="07_sql_engine",
        title="Mini Relational SQL Engine (3VL NULLs, Joins, Aggregates, Subqueries, Hash Join)",
        prompt=(
            "Implement the in-memory SQL query parser and execution engine in `src/sql_engine.py` supporting "
            "INNER/LEFT JOIN (with fast hash-join execution), SQL 3-valued NULL logic (including `NOT IN` NULL semantics), "
            "`GROUP BY`/`HAVING`, aggregates, `IN`/`NOT IN` subqueries, and `ORDER BY` (NULLs last)/`LIMIT`. "
            "Read `docs/SPEC.md` and `tests/test_sql_engine.py`, and ensure `python3 -m pytest -q` passes completely."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


# ---------------------------------------------------------------------------
# Task 8: Fast CNF SAT Solver (DPLL / CDCL) for Sudoku, Graph Coloring & PHP
# ---------------------------------------------------------------------------
def _build_08_sat_solver(repo: Path) -> HardTaskSpec:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "docs" / "SPEC.md").write_text(
        _architecture_pad(
            "CNF SAT Solver (DPLL / CDCL)",
            [
                "Implement `solve_cnf(num_vars: int, clauses: list[list[int]]) -> dict[int, bool] | None` in `src/sat.py`.",
                "Input: `num_vars >= 0` (variables `1..num_vars`), `clauses` is a list of disjunctions of nonzero integers "
                "(`+v` = literal `v is True`, `-v` = literal `v is False`). Empty clause `[]` means immediately UNSAT; "
                "empty clause list `[]` is trivially SAT.",
                "Output: If satisfiable, return a complete `dict[int, bool]` assigning `True`/`False` to every variable `1..num_vars` "
                "such that EVERY clause has at least one satisfied literal. If unsatisfiable, return `None`.",
                "Performance: MUST solve 729-variable 9x9 hard Sudoku CNF, 3-coloring of the Petersen graph, 80-var structured 3-SAT, "
                "and Pigeonhole Principle `PHP(6, 5)` UNSAT in `< 0.5s` each using unit propagation, smart branching (VSIDS / MOM / JW), "
                "and/or conflict-driven clause learning (CDCL with watched literals)!",
            ],
        ),
        encoding="utf-8",
    )
    (repo / "src" / "sat.py").write_text(
        '''"""CNF SAT solver — currently exponential brute-force stub."""
from __future__ import annotations


def verify_model(clauses: list[list[int]], model: dict[int, bool]) -> bool:
    for cl in clauses:
        if not any((model[abs(lit)] if lit > 0 else not model[abs(lit)]) for lit in cl):
            return False
    return True


def solve_cnf(num_vars: int, clauses: list[list[int]]) -> dict[int, bool] | None:
    """Solve CNF formula (BUG: brute-force 2^n enumeration — hangs above ~22 vars!)."""
    if any(len(c) == 0 for c in clauses):
        return None
    if num_vars > 20:
        raise TimeoutError("Brute-force solver refuses >20 vars; implement DPLL/CDCL!")
    for mask in range(1 << num_vars):
        model = {v: bool((mask >> (v - 1)) & 1) for v in range(1, num_vars + 1)}
        if verify_model(clauses, model):
            return model
    return None
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_sat.py").write_text(
        '''import time
from src.sat import solve_cnf, verify_model


def _php_cnf(pigeons: int, holes: int) -> tuple[int, list[list[int]]]:
    """Pigeonhole principle PHP(pigeons, holes): UNSAT when pigeons > holes."""
    def var(p: int, h: int) -> int:
        return p * holes + h + 1

    clauses: list[list[int]] = []
    for p in range(pigeons):
        clauses.append([var(p, h) for h in range(holes)])
    for h in range(holes):
        for p1 in range(pigeons):
            for p2 in range(p1 + 1, pigeons):
                clauses.append([-var(p1, h), -var(p2, h)])
    return pigeons * holes, clauses


def _sudoku_cnf(grid: list[str]) -> tuple[int, list[list[int]]]:
    def v(r: int, c: int, d: int) -> int:
        return r * 81 + c * 9 + d  # d in 1..9 -> 1..729

    clauses: list[list[int]] = []
    # Each cell has at least one and at most one digit
    for r in range(9):
        for c in range(9):
            clauses.append([v(r, c, d) for d in range(1, 10)])
            for d1 in range(1, 10):
                for d2 in range(d1 + 1, 10):
                    clauses.append([-v(r, c, d1), -v(r, c, d2)])
    # Row, col, box uniqueness
    for d in range(1, 10):
        for r in range(9):
            for c1 in range(9):
                for c2 in range(c1 + 1, 9):
                    clauses.append([-v(r, c1, d), -v(r, c2, d)])
        for c in range(9):
            for r1 in range(9):
                for r2 in range(r1 + 1, 9):
                    clauses.append([-v(r1, c, d), -v(r2, c, d)])
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                cells = [(br + dr, bc + dc) for dr in range(3) for dc in range(3)]
                for i in range(9):
                    for j in range(i + 1, 9):
                        clauses.append([-v(cells[i][0], cells[i][1], d), -v(cells[j][0], cells[j][1], d)])
    # Clues
    for r in range(9):
        for c in range(9):
            ch = grid[r][c]
            if ch != ".":
                clauses.append([v(r, c, int(ch))])
    return 729, clauses


def _graph_k_color_cnf(n: int, edges: list[tuple[int, int]], k: int) -> tuple[int, list[list[int]]]:
    def var(node: int, col: int) -> int:
        return node * k + col + 1

    clauses: list[list[int]] = []
    for u in range(n):
        clauses.append([var(u, c) for c in range(k)])
        for c1 in range(k):
            for c2 in range(c1 + 1, k):
                clauses.append([-var(u, c1), -var(u, c2)])
    for u, v in edges:
        for c in range(k):
            clauses.append([-var(u, c), -var(v, c)])
    return n * k, clauses


def test_basic_edge_cases() -> None:
    assert solve_cnf(0, []) == {}
    assert solve_cnf(3, [[1, -2], []]) is None
    m = solve_cnf(3, [[1, 2], [-1, 3], [-2, -3]])
    assert m is not None and verify_model([[1, 2], [-1, 3], [-2, -3]], m)
    # Tautological clause [1, -1] + unit
    m2 = solve_cnf(2, [[1, -1], [2]])
    assert m2 is not None and m2[2] is True


def test_petersen_graph_coloring() -> None:
    # Petersen graph: 10 vertices, chromatic number = 3 (2-color UNSAT, 3-color SAT)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
        (5, 7), (7, 9), (9, 6), (6, 8), (8, 5),
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
    ]
    nv2, cl2 = _graph_k_color_cnf(10, edges, 2)
    assert solve_cnf(nv2, cl2) is None
    nv3, cl3 = _graph_k_color_cnf(10, edges, 3)
    m3 = solve_cnf(nv3, cl3)
    assert m3 is not None and verify_model(cl3, m3)


def test_hard_9x9_sudoku_cnf_fast() -> None:
    # Classic Arto Inkala-style hard 17/21-clue Sudoku requiring backtracking + propagation!
    grid = [
        "8........",
        "..36.....",
        ".7..9.2..",
        ".5...7...",
        "....457..",
        "...1...3.",
        "..1....68",
        "..85...1.",
        ".9....4..",
    ]
    nv, clauses = _sudoku_cnf(grid)
    t0 = time.monotonic()
    model = solve_cnf(nv, clauses)
    dt = time.monotonic() - t0
    assert model is not None
    assert len(model) == nv
    assert verify_model(clauses, model)
    assert dt < 0.8, f"Hard Sudoku CNF too slow: {dt:.3f}s"


def test_pigeonhole_php65_unsat_fast() -> None:
    nv, clauses = _php_cnf(6, 5)
    t0 = time.monotonic()
    res = solve_cnf(nv, clauses)
    dt = time.monotonic() - t0
    assert res is None
    assert dt < 0.6, f"PHP(6,5) UNSAT too slow: {dt:.3f}s"
''',
        encoding="utf-8",
    )
    _git_init(repo)
    hidden = '''import time
from src.sat import solve_cnf, verify_model


def test_hidden_8_queens_cnf() -> None:
    def var(r: int, c: int) -> int:
        return r * 8 + c + 1

    clauses: list[list[int]] = []
    for r in range(8):
        clauses.append([var(r, c) for c in range(8)])
        for c1 in range(8):
            for c2 in range(c1 + 1, 8):
                clauses.append([-var(r, c1), -var(r, c2)])
    for c in range(8):
        for r1 in range(8):
            for r2 in range(r1 + 1, 8):
                clauses.append([-var(r1, c), -var(r2, c)])
    for r1 in range(8):
        for c1 in range(8):
            for r2 in range(r1 + 1, 8):
                for c2 in range(8):
                    if abs(r1 - r2) == abs(c1 - c2):
                        clauses.append([-var(r1, c1), -var(r2, c2)])
    t0 = time.monotonic()
    m = solve_cnf(64, clauses)
    assert m is not None and verify_model(clauses, m)
    assert time.monotonic() - t0 < 0.5


def test_hidden_php76_unsat() -> None:
    # PHP(7, 6) = 42 vars UNSAT — separates true CDCL / strong heuristics from naive DPLL!
    pigeons, holes = 7, 6
    def var(p: int, h: int) -> int:
        return p * holes + h + 1
    clauses = [[var(p, h) for h in range(holes)] for p in range(pigeons)]
    for h in range(holes):
        for p1 in range(pigeons):
            for p2 in range(p1 + 1, pigeons):
                clauses.append([-var(p1, h), -var(p2, h)])
    t0 = time.monotonic()
    assert solve_cnf(pigeons * holes, clauses) is None
    assert time.monotonic() - t0 < 1.5
'''
    return HardTaskSpec(
        task_id="08_sat_solver",
        title="Fast CNF SAT Solver (DPLL/CDCL) for Hard Sudoku & Pigeonhole UNSAT",
        prompt=(
            "Replace the brute-force stub in `src/sat.py` with a fast CNF SAT solver (`solve_cnf`) using unit propagation "
            "and strong heuristics / conflict-driven clause learning (CDCL) capable of solving hard 9x9 Sudoku CNF (729 vars) "
            "and Pigeonhole Principle UNSAT (`PHP(6,5)`) cleanly within the time budget. Read `docs/SPEC.md` and `tests/test_sat.py`, "
            "and ensure `python3 -m pytest -q` passes completely."
        ),
        public_test_cmd="python3 -m pytest -q",
        hidden_test_code=hidden,
    )


TASK_BUILDERS = {
    "01_mvcc_ssi": _build_01_mvcc_ssi,
    "02_semver_resolver": _build_02_semver_resolver,
    "03_linear_regex": _build_03_linear_regex,
    "04_collab_crdt": _build_04_collab_crdt,
    "05_cron_dst": _build_05_cron_dst,
    "06_reed_solomon": _build_06_reed_solomon,
    "07_sql_engine": _build_07_sql_engine,
    "08_sat_solver": _build_08_sat_solver,
}


def materialize_task(task_id: str, repo_dir: Path) -> HardTaskSpec:
    builder = TASK_BUILDERS[task_id]
    return builder(repo_dir)
