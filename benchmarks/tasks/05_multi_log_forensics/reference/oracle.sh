#!/usr/bin/env bash
set -euo pipefail
python3 - <<'EOF'
import json, re
from pathlib import Path
worker = Path("logs/worker.log").read_text(encoding="utf-8")
req_id = re.search(r"ERR_POOL_EXHAUSTED\s+request_id=(\S+)", worker).group(1)
gw = Path("logs/gateway.log").read_text(encoding="utf-8")
m_gw = re.search(rf"request_id={re.escape(req_id)}\s+endpoint=(\S+)\s+status=\d+\s+deploy_tag=(\S+)", gw)
endpoint, deploy_tag = m_gw.group(1), m_gw.group(2)
cnt_503 = sum(1 for ln in gw.splitlines() if "status=503" in ln)
dep = Path("logs/deploy.log").read_text(encoding="utf-8")
commit_sha = re.search(rf"deploy_tag={re.escape(deploy_tag)}\s+commit_sha=(\S+)", dep).group(1)
Path("diagnosis.json").write_text(json.dumps({
    "request_id": req_id,
    "endpoint": endpoint,
    "deploy_tag": deploy_tag,
    "commit_sha": commit_sha,
    "status_503_count": cnt_503,
}, indent=2) + "\n", encoding="utf-8")
EOF
