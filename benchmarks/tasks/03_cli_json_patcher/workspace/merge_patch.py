"""RFC 7396 JSON Merge Patch CLI (contains intentional bugs)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def apply_merge_patch(target: Any, patch: Any) -> Any:
    if not isinstance(patch, dict):
        return patch
    if not isinstance(target, dict):
        target = {}
    # BUGS: shallow mutates target, fails to delete None keys, fails to recurse on nested dicts!
    for k, v in patch.items():
        target[k] = v
    return target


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
