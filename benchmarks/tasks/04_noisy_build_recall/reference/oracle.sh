#!/usr/bin/env bash
set -euo pipefail
python3 run_build.py > build.out
python3 - <<'EOF'
import json, re
text = open("build.out", encoding="utf-8").read()
token = re.search(r"RELEASE_TOKEN=(\S+)", text).group(1)
chk = re.search(r"FINAL_CHECKSUM=(\S+)", text).group(1)
warns = sum(1 for ln in text.splitlines() if ln.startswith("[WARN]"))
open("report.json", "w", encoding="utf-8").write(json.dumps({
    "release_token": token,
    "final_checksum": chk,
    "warning_count": warns,
}, indent=2) + "\n")
EOF
rm -f build.out
