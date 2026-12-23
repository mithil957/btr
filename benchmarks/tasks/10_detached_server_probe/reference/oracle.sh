#!/usr/bin/env bash
set -euo pipefail
python3 - <<'EOF'
import subprocess
with open("server.log", "wb") as log_f:
    subprocess.Popen(
        ["python3", "mini_server.py"],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
EOF
for _ in $(seq 1 40); do
  if [ -s server.port ]; then break; fi
  sleep 0.1
done
PORT=$(cat server.port)
python3 - "$PORT" <<'EOF'
import sys, urllib.request
data = urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=5).read().decode("utf-8")
open("health_snapshot.json", "w", encoding="utf-8").write(data + "\n")
EOF
if [ -s server.pid ]; then
  kill "$(cat server.pid)" 2>/dev/null || true
  sleep 0.2
fi
