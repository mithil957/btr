#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > service.ini
[service]
host = 127.0.0.1
port = 8080
mode = production
max_connections = 32
EOF
python3 check_service.py --fast > check_passed.txt
