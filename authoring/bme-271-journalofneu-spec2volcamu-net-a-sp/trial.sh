#!/bin/bash
set -eu
a="$(dirname "$(realpath "$0")")"
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a:/a:ro" "bmebench-a-$id:dev" bash -ec "${3:-/solution/solve.sh}; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; PYTHONPATH=/workspace:/tests python3 /a/trial.py $1 $2"
