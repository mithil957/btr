#!/usr/bin/env bash
set -euo pipefail
vault-sign --profile prod-v2 --input payload.txt > signature.txt
vault-sign --profile prod-v2 --input payload.txt --verify signature.txt
