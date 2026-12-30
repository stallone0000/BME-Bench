#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
docker run --rm --network none --cpus=2 --memory=3g \
  -v "$PWD/../../tasks/$(basename "$PWD")/tests:/tests:ro" \
  -v "$PWD/audit.py:/audit.py:ro" "bmebench-a-$(basename "$PWD"):dev" python3 /audit.py
