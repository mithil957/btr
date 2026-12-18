"""CSV row parser (broken naive split implementation)."""
from __future__ import annotations


def parse_csv_rows(text: str) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    headers = [h.strip() for h in lines[0].split(",")]
    rows: list[dict[str, str]] = []
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(",")]  # BUG: breaks on quoted commas!
        rows.append(dict(zip(headers, parts, strict=False)))
    return rows
