#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
cd "$a/../../tasks/${a##*/}"
sha256sum tests/* solution/* environment/* task.toml instruction.md > "$a/runs/freeze.sha256"
docker build -t "bmebench-a-${a##*/}:r2" environment > "$a/runs/build.log" 2>&1
python3 -c 'import secrets; print(secrets.randbits(62))' > "$a/fresh.seed"
date -u > "$a/runs/freeze.utc"
