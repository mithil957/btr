#!/usr/bin/env bash
set -euo pipefail
KEY=$(python3 step1_emit.py | sed -n 's/^EPHEMERAL_KEY=//p')
FACTOR=$(python3 step2_noise.py | sed -n 's/^STEP2_FACTOR=//p')
python3 - "$KEY" "$FACTOR" <<'EOF'
import hashlib, json, sys
key, factor = sys.argv[1], int(sys.argv[2])
digest = hashlib.sha256(f"{key}:{factor}".encode()).hexdigest()[:12]
open("answer.json", "w", encoding="utf-8").write(json.dumps({
    "ephemeral_key": key,
    "step2_factor": factor,
    "combined_sha256_prefix": digest,
}, indent=2) + "\n")
EOF
