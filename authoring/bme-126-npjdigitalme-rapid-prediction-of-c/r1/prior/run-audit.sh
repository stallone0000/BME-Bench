#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
    -v "$a/audit.py:/workspace/audit.py:ro" \
    -v "$a/a-controls:/controls:ro" -v "$t/tests:/tests:ro" \
    "bmebench-a-$id:dev" bash -ec '/controls/standalone_bypass.sh; python3 audit.py' | tee "$a/evidence/audit.log"
