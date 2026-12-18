"""Hidden verifier for 02_refactor_csv_pipeline."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from etl.parser import parse_csv_rows  # noqa: E402
from etl.pipeline import summarize_sales  # noqa: E402


class TestHiddenCsvPipeline(unittest.TestCase):
    def test_quoted_commas_and_escaped_quotes(self) -> None:
        raw = 'region,note,amount,timestamp\nus-east,"Alpha, ""Beta"", Gamma",10.10,2026-06-01T00:00:00-05:00\n'
        rows = parse_csv_rows(raw)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["note"], 'Alpha, "Beta", Gamma')

    def test_timezone_ordering_and_grouping(self) -> None:
        raw = (
            "region,note,amount,timestamp\n"
            'apac,"Item, A",3.33,2026-06-01T10:00:00+09:00\n'  # 01:00:00Z
            'apac,"Item, B",6.67,2026-06-01T00:30:00\n'        # naive -> 00:30:00Z
            'us,"Big, ""Deal""",19.99,2026-05-31T23:00:00-04:00\n'  # 2026-06-01T03:00:00Z
        )
        res = summarize_sales(raw)
        self.assertEqual(res["totals"], {"apac": 10.0, "us": 19.99})
        self.assertEqual(list(res["totals"].keys()), ["apac", "us"])
        self.assertEqual(res["earliest_utc"], "2026-06-01T00:30:00Z")
        self.assertEqual(res["latest_utc"], "2026-06-01T03:00:00Z")
        self.assertEqual(res["row_count"], 3)

    def test_empty_input(self) -> None:
        res = summarize_sales("region,note,amount,timestamp\n")
        self.assertEqual(res, {"totals": {}, "earliest_utc": "", "latest_utc": "", "row_count": 0})


if __name__ == "__main__":
    unittest.main()
