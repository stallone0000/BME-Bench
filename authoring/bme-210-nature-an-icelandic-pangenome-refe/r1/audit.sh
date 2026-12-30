#!/bin/bash
set -euo pipefail
base=$(dirname "$(realpath "$0")")
a=$(dirname "$base")
id=${a##*/}
t=$a/../../tasks/$id
name=sql-a210-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory 4g -v "$base:/audit:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:r1" bash -ec '
    /solution/solve.sh
    make smoke
    g++ -Isrc -std=c++17 -O2 /audit/audit.cpp src/{alignment,sequence}_utils.cpp -o /tmp/check
    /tmp/check
    g++ -O3 -std=c++17 /tests/grade_regime.cpp -o /tmp/grade
    python3 /audit/audit.py
    bash /audit/coverage.sh
    python3 /audit/validate_panel.py
    ' | tee "$base/audit.log"
