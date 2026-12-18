"""Quick public check script."""
from __future__ import annotations

from etl.pipeline import summarize_sales

SAMPLE = """region,note,amount,timestamp
us-west,"Widget, Pro",12.50,2026-05-01T14:00:00+02:00
eu-central,"Gadget ""XL"", v2",7.25,2026-05-01T11:30:00Z
"""

res = summarize_sales(SAMPLE)
assert res["totals"] == {"eu-central": 7.25, "us-west": 12.5}, f"bad totals: {res}"
assert res["earliest_utc"] == "2026-05-01T11:30:00Z", f"bad earliest: {res}"
assert res["latest_utc"] == "2026-05-01T12:00:00Z", f"bad latest: {res}"
assert res["row_count"] == 2
print("PUBLIC CHECK PASSED")
