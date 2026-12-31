#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
d=$(dirname "$(dirname "$a")")/tasks/$id
name=sql-294-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory=3g -v "$d/tests:/tests:ro" -v "$a/r1:/audit:ro" "bmebench-a-$id:r1" python3 /audit/audit.py | tee "$a/r1/final-audit.log"
