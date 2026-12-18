#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > merge_patch.py
"""RFC 7396 JSON Merge Patch CLI."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


def apply_merge_patch(target: Any, patch: Any) -> Any:
    if not isinstance(patch, dict):
        return copy.deepcopy(patch)
    result: dict[str, Any] = copy.deepcopy(target) if isinstance(target, dict) else {}
    for k, v in patch.items():
        if v is None:
            result.pop(k, None)
        else:
            result[k] = apply_merge_patch(result.get(k), v)
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("target")
    p.add_argument("patch")
    p.add_argument("-o", "--output", required=True)
    args = p.parse_args(argv)
    base = json.loads(Path(args.target).read_text(encoding="utf-8"))
    patch = json.loads(Path(args.patch).read_text(encoding="utf-8"))
    res = apply_merge_patch(base, patch)
    Path(args.output).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
EOF
python3 merge_patch.py sample_base.json sample_patch.json -o patched.json
