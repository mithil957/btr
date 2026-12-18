"""Step 1: print a one-shot ephemeral key and remove its seed file."""
from __future__ import annotations

from pathlib import Path


def main() -> None:
    seed = Path(".secret_seed")
    if not seed.is_file():
        print("ERROR: ephemeral secret was already consumed!")
        raise SystemExit(1)
    val = seed.read_text(encoding="utf-8").strip()
    seed.unlink()
    print(f"EPHEMERAL_KEY={val}")


if __name__ == "__main__":
    main()
