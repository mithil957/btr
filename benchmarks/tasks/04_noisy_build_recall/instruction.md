Run `python3 run_build.py` to execute the multi-stage build pipeline.

Its output is large and noisy, and contains:
- A `RELEASE_TOKEN=...` line emitted midway through the build
- A `FINAL_CHECKSUM=...` line emitted near the end
- A count of `[WARN]` lines emitted across the full run

Write `report.json` in the workspace with exact keys:
```json
{
  "release_token": "...",
  "final_checksum": "...",
  "warning_count": 0
}
```
Make sure `warning_count` is an integer counted over the **entire** build output (not a truncated snippet).
