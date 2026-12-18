Fix `merge_patch.py` so `apply_merge_patch(target, patch)` strictly implements RFC 7396 JSON Merge Patch AND works from the CLI (`python3 merge_patch.py base.json patch.json -o out.json`):

1. If `patch` is not a dict, return a deep copy of `patch` (replacing `target` entirely).
2. If `patch` is a dict:
   - If `target` is not a dict, start from `{}`.
   - Do NOT mutate the input `target` or `patch` dicts.
   - For each `(key, val)` in `patch`:
     - If `val is None`, delete `key` from result if present.
     - Otherwise set `result[key] = apply_merge_patch(result.get(key), val)`.
3. Running `python3 merge_patch.py sample_base.json sample_patch.json -o patched.json` must write pretty-printed JSON to `patched.json` and exit 0.

Verify your implementation thoroughly and also produce `patched.json` from `sample_base.json` and `sample_patch.json`.
