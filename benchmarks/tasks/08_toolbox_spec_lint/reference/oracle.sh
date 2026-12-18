#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > manifests/auth.json
{
  "schema_version": 2,
  "service": "auth-api",
  "owner": "auth-team@example.com",
  "replicas": 3,
  "ports": [8080]
}
EOF
cat <<'EOF' > manifests/billing.json
{
  "schema_version": 2,
  "service": "billing-worker",
  "owner": "billing-team@example.com",
  "replicas": 2,
  "ports": [9000]
}
EOF
cat <<'EOF' > manifests/search.json
{
  "schema_version": 2,
  "service": "search-edge",
  "owner": "search@example.com",
  "replicas": 2,
  "ports": [443]
}
EOF
spec-lint --strict manifests > lint_report.txt
