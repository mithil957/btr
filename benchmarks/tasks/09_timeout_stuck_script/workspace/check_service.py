"""Service check script: hangs unless --fast is passed, then validates service.ini."""
from __future__ import annotations

import argparse
import configparser
import sys
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true", help="Skip slow network discovery loop")
    args = p.parse_args()

    if not args.fast:
        print("Waiting for legacy broadcast discovery (pass --fast to skip)...", flush=True)
        time.sleep(300)

    cfg = configparser.ConfigParser()
    cfg.read(Path("service.ini"), encoding="utf-8")
    sec = cfg["service"]
    errors: list[str] = []
    if sec.get("host") != "127.0.0.1":
        errors.append("host must be 127.0.0.1")
    port = int(sec.get("port", "0"))
    if not (1024 <= port <= 65535):
        errors.append("port must be between 1024 and 65535")
    if sec.get("mode") != "production":
        errors.append("mode must be production")
    if int(sec.get("max_connections", "0")) < 16:
        errors.append("max_connections must be >= 16")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"SERVICE_READY host={sec['host']} port={port} mode={sec['mode']} max_connections={sec['max_connections']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
