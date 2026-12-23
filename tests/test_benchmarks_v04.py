"""Offline unit tests for Ticket 19 benchmark infrastructure upgrades.

Verifies:
  - Leak-free LongMemEval-S session ID anonymization (`sess_001`..`sess_NNN`, zero `answer_*`/`*_abs` strings).
  - `export_harbor.py` timeout wall-time + partial `memory.db` token recovery and exact `cost_usd` computation.
  - `BtrHttpHarborAgent` provider/model slug parsing.
  - Deterministic `long_horizon_eval.py` workspace creation and verification.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from benchmarks.export_harbor import export_harbor_job
from benchmarks.harbor_agents import parse_provider_and_model
from benchmarks.long_horizon_eval import create_long_horizon_workspace, verify_long_horizon_workspace
from benchmarks.longmemeval_runner import (
    anonymize_haystack,
    seed_anonymized_history_files,
    seed_anonymized_memory_db,
)

from btr.memory import MemoryStore
from btr.types import EventType


class TestBenchmarksV04(unittest.TestCase):
    def test_longmemeval_anonymization_eliminates_all_ground_truth_id_leaks(self) -> None:
        leaky_item = {
            "question_id": "q_123_abs",
            "haystack_session_ids": ["answer_280352e9", "distractor_01", "answer_586de428_abs"],
            "haystack_dates": [
                "2023/05/12 (Fri) 14:30",
                "2023/04/01 (Sat) 09:00",
                "2023/06/20 (Tue) 18:15",
            ],
            "haystack_sessions": [
                [{"role": "user", "content": "Fact A"}, {"role": "assistant", "content": "Noted A"}],
                [{"role": "user", "content": "Noise"}, {"role": "assistant", "content": "Ok"}],
                [{"role": "user", "content": "Fact B"}, {"role": "assistant", "content": "Noted B"}],
            ],
        }

        anon = anonymize_haystack(leaky_item)
        # Chronological order: Apr -> May -> Jun -> sess_001, sess_002, sess_003
        self.assertEqual([a[0] for a in anon], ["sess_001", "sess_002", "sess_003"])
        self.assertEqual(anon[0][3][0]["content"], "Noise")
        self.assertEqual(anon[1][3][0]["content"], "Fact A")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "memory.db"
            n_db = seed_anonymized_memory_db(db, leaky_item)
            self.assertEqual(n_db, 6)

            conn = sqlite3.connect(db)
            try:
                sids = [r[0] for r in conn.execute("SELECT session_id FROM sessions ORDER BY session_id").fetchall()]
                ev_sids = [r[0] for r in conn.execute("SELECT DISTINCT session_id FROM events").fetchall()]
                self.assertEqual(sids, ["sess_001", "sess_002", "sess_003"])
                self.assertEqual(sorted(ev_sids), ["sess_001", "sess_002", "sess_003"])
                # Zero trace of `answer_` or `_abs` anywhere in DB metadata/IDs!
                dump = "\n".join(str(row) for row in conn.execute("SELECT * FROM sessions").fetchall())
                self.assertNotIn("answer_", dump)
                self.assertNotIn("_abs", dump)
            finally:
                conn.close()

            work = root / "work"
            work.mkdir()
            n_files = seed_anonymized_history_files(work, leaky_item)
            self.assertEqual(n_files, 6)
            filenames = sorted(p.name for p in (work / "history").iterdir())
            self.assertEqual(filenames, ["index.tsv", "sess_001.txt", "sess_002.txt", "sess_003.txt"])
            idx_text = (work / "history" / "index.tsv").read_text(encoding="utf-8")
            self.assertNotIn("answer_", idx_text)
            self.assertNotIn("_abs", idx_text)

    def test_export_harbor_recovers_timeout_wall_time_partial_usage_and_cost_usd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job_dir = root / "job_timeout_test"
            trial_dir = job_dir / "curl-ssl__abc123"
            agent_dir = trial_dir / "agent"
            agent_dir.mkdir(parents=True)

            # Simulate AgentTimeoutError: agent_result is empty/null, but result.json has timestamps & memory.db has partial turns!
            (trial_dir / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": "curl-ssl",
                        "trial_name": "curl-ssl__abc123",
                        "agent_info": {
                            "name": "btr-http",
                            "model_info": {"name": "deepseek/deepseek-flash"},
                        },
                        "agent_result": None,
                        "agent_execution": {
                            "started_at": "2026-12-23T10:00:00Z",
                            "finished_at": "2026-12-23T10:15:00Z",
                        },
                        "exception_info": {"exception_type": "AgentTimeoutError"},
                        "verifier_result": {"rewards": {"reward": 0.0}},
                    }
                ),
                encoding="utf-8",
            )

            with MemoryStore(agent_dir / "memory.db") as store:
                store.upsert_session("s1", source="btr", title="curl-ssl")
                store.append_event(
                    "s1",
                    source="btr",
                    event_type=EventType.ASSISTANT,
                    role="assistant",
                    content="Checking build",
                    payload={"input_tokens": 100_000, "cached_tokens": 50_000, "output_tokens": 2_000, "thinking_tokens": 500},
                    seq=0,
                )
                store.append_event(
                    "s1",
                    source="btr",
                    event_type=EventType.TOOL_CALL,
                    role="assistant",
                    content="make",
                    payload={"command": "make"},
                    seq=1,
                )
                store.append_event(
                    "s1",
                    source="btr",
                    event_type=EventType.TOOL_RESULT,
                    role="tool",
                    content="ok",
                    payload={"command": "make", "exit_code": 0, "duration_s": 12.5, "killed": False},
                    seq=2,
                )

            out_jsonl = root / "out.jsonl"
            recs = export_harbor_job(job_dir, suite="tb-pro", out_jsonl=out_jsonl)
            self.assertEqual(len(recs), 1)
            r = recs[0]
            self.assertEqual(r["status"], "timeout")
            self.assertAlmostEqual(r["wall_s"], 900.0)
            self.assertEqual(r["turns"], 1)
            self.assertEqual(r["tool_calls"], 1)
            self.assertEqual(r["input_tokens"], 100_000)
            self.assertEqual(r["cached_tokens"], 50_000)
            self.assertEqual(r["output_tokens"], 2_000)
            self.assertGreater(r["cost_usd"], 0.0)

    def test_parse_provider_and_model(self) -> None:
        self.assertEqual(parse_provider_and_model("meta/muse-spark-1.3"), ("meta", "muse-spark-1.3"))
        self.assertEqual(parse_provider_and_model("google/gemini-4-hydrogen"), ("gemini", "gemini-4-hydrogen"))
        self.assertEqual(parse_provider_and_model("deepseek/deepseek-flash"), ("deepseek", "deepseek-flash"))
        self.assertEqual(parse_provider_and_model("muse-ember-1.1"), ("meta", "muse-ember-1.1"))

    def test_long_horizon_workspace_and_verifier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            scen = create_long_horizon_workspace(work, seed=42, n_stages=6)
            self.assertEqual(len(scen.expected_tokens), 4)
            # Initially all service tests fail and incident_report.json is missing.
            v0 = verify_long_horizon_workspace(work, scen)
            self.assertFalse(v0["passed"])
            self.assertFalse(v0["tests_passed"])
            self.assertEqual(v0["recall_hits"], 0)

            # Diagnostic log size guarantees realistic >120k context saturation over 12 stages.
            diag1 = (work / "scripts" / "diag_01.log").read_text(encoding="utf-8")
            self.assertGreaterEqual(len(diag1), 34_000)
            self.assertIn(scen.expected_tokens["FORENSIC_TOKEN_S01"], diag1)

            # Writing correct incident_report.json yields 4/4 recall even before fixing service tests.
            (work / "incident_report.json").write_text(json.dumps(scen.expected_tokens), encoding="utf-8")
            v1 = verify_long_horizon_workspace(work, scen)
            self.assertEqual(v1["recall_hits"], 4)
            self.assertAlmostEqual(v1["recall_accuracy"], 1.0)
            self.assertFalse(v1["passed"])  # services still buggy


if __name__ == "__main__":
    unittest.main()
