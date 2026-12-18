"""Step 2: emit large noisy log output and a final numeric factor."""
from __future__ import annotations


def main() -> None:
    for i in range(600):
        print(f"[TRACE {i:04d}] telemetry_frame payload={'z' * 64} status=nominal")
    print("STEP2_FACTOR=37")


if __name__ == "__main__":
    main()
