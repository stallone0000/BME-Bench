#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
id=$(basename "$(dirname "$PWD")")
t=$(realpath ../../../tasks/$id)
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
  -v "$t/solution:/solution:ro" -v "$t/tests:/frozen:ro" -v "$PWD/audit.py:/audit.py:ro" \
  "bmebench-a-$id:r1" bash -ec '/solution/solve.sh; PYTHONPATH=/workspace:/frozen python3 /audit.py' >audit.log 2>&1
cat audit.log
