#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --network none --memory 4g --memory-swap 4g --cpus 2 \
    -v "$(realpath "$a/upstream-repo"):/source:ro" -v "$a/parity.py:/workspace/parity.py:ro" \
    -v "$t/solution:/solution:ro" "bmebench-a-$id:r1" bash -ec '
    uname -m
    python3 parity.py
    python3 smoke.py
    bash /solution/solve.sh
    python3 smoke.py' | tee "$a/round1/audit.log"
