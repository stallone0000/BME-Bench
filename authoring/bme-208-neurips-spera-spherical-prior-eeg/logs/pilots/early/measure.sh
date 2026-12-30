#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$a/diagnostics:/out" bmebench-a-$id:dev bash -ec 'bash /solution/solve.sh; PYTHONPATH=/workspace:/tests:/controls python3 /out/measure.py "$@"' -- "$@" >"$a/diagnostics/$1.log" 2>&1
