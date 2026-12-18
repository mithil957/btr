"""Sales summary pipeline (broken timezone handling)."""
from __future__ import annotations

from typing import Any

from .parser import parse_csv_rows


def normalize_utc(raw: str) -> str:
    # BUG: does not convert timezone offsets to UTC!
    return raw.strip()


def summarize_sales(csv_text: str) -> dict[str, Any]:
    rows = parse_csv_rows(csv_text)
    totals: dict[str, float] = {}
    stamps: list[str] = []
    for row in rows:
        region = row["region"]
        amt = float(row["amount"])
        totals[region] = totals.get(region, 0.0) + amt
        stamps.append(normalize_utc(row["timestamp"]))
    stamps.sort()
    return {
        "totals": {k: round(totals[k], 2) for k in sorted(totals)},
        "earliest_utc": stamps[0] if stamps else "",
        "latest_utc": stamps[-1] if stamps else "",
        "row_count": len(rows),
    }
