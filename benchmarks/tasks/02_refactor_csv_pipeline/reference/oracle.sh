#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > etl/parser.py
"""CSV row parser supporting RFC 4180 quoting."""
from __future__ import annotations

import csv
import io


def parse_csv_rows(text: str) -> list[dict[str, str]]:
    if not text.strip():
        return []
    reader = csv.DictReader(io.StringIO(text))
    rows: list[dict[str, str]] = []
    for raw_row in reader:
        cleaned = {str(k).strip(): str(v or "").strip() for k, v in raw_row.items() if k is not None}
        if any(cleaned.values()):
            rows.append(cleaned)
    return rows
EOF
cat <<'EOF' > etl/pipeline.py
"""Sales summary pipeline with canonical UTC normalization."""
from __future__ import annotations

import datetime as dt
from typing import Any

from .parser import parse_csv_rows


def normalize_utc(raw: str) -> str:
    parsed = dt.datetime.fromisoformat(raw.strip())
    utc_dt = parsed.replace(tzinfo=dt.UTC) if parsed.tzinfo is None else parsed.astimezone(dt.UTC)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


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
EOF
python3 run_check.py
