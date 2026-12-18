Fix the multi-file CSV ETL pipeline in `etl/parser.py` and `etl/pipeline.py`:

1. `etl/parser.py`: `parse_csv_rows(text)` must properly handle quoted fields containing commas and escaped quotes (using `csv.DictReader`), stripping surrounding whitespace from keys and values while keeping internal commas intact.
2. `etl/pipeline.py`: `summarize_sales(csv_text)` must:
   - Normalize every `timestamp` field (supports `Z`, explicit offsets like `+02:00` or `-05:00`, or naive treated as UTC) to canonical UTC ISO `YYYY-MM-DDTHH:MM:SSZ`.
   - Group revenue totals (`amount` as float, rounded to 2 decimal places) by `region`, sorted alphabetically by region.
   - Return `{"totals": {region: total}, "earliest_utc": ..., "latest_utc": ..., "row_count": N}` (for empty rows, `earliest_utc` and `latest_utc` are `""`).

Verify with `python3 run_check.py`.
