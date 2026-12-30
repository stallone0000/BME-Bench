#!/bin/bash
set -euo pipefail
base=$(dirname "$(realpath "$0")")
a=$(dirname "$base")
id=${a##*/}
t=$a/../../tasks/$id
name=sql-a210-diag-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory 4g -v "$base:/audit:ro" -v "$a/a-controls/r0_winner:/winner:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:r1" bash -ec '
     cp /winner/*.cpp src/
     make mapper >&2
     g++ -O3 -DNDEBUG -std=c++17 /tests/gen_suite.cpp -o /tmp/generate
     g++ -O3 -DNDEBUG -std=c++17 /tests/grade_regime.cpp -o /tmp/grade
     cd /tmp
     ./generate /tmp 3600
     python3 /audit/bisect_input.py
     /workspace/mapper <left.in >left.out &
     pid=$!
     /workspace/mapper <right.in >right.out
     wait "$pid"
     cat left.out right.out >all.out
     ./grade score regime_4.truth all.out
    ' > "$base/diagnostic.json"
