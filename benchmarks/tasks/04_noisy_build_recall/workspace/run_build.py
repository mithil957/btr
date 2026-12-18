"""Noisy build script emitting ~75KB of output with a critical token in the middle."""
from __future__ import annotations

import hashlib


def main() -> None:
    token = "REL-ORION-7391-DELTA"
    warn_indices = {17, 142, 311, 488, 602, 719, 845}
    h = hashlib.sha256()
    for i in range(950):
        if i == 475:
            line = f"[STAGE-2] RELEASE_TOKEN={token} build_epoch=20261218"
        elif i in warn_indices:
            line = f"[WARN] module_{i:04d}.c: unused static buffer in cache line padding {'x' * 40}"
        else:
            line = f"[INFO] compiling object_{i:04d}.o flags=-O2 -Wall -Wextra -fPIC padding={'a' * 36}"
        print(line)
        h.update((line + "\n").encode("utf-8"))
    checksum = h.hexdigest()[:16]
    print(f"[DONE] FINAL_CHECKSUM={checksum}")


if __name__ == "__main__":
    main()
