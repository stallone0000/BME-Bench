#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$a/../../tasks/$id"
for c in "$@"; do
  docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "sql-$id-control-$c" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "bmebench-a-$id:dev" bash -ec '
    if [ "$1" = oracle ]; then
      /solution/solve.sh
      python3 smoke.py
    else
      bash "/controls/$1.sh"
    fi
    time /tests/test.sh
    echo reward "$(cat /logs/verifier/reward.txt)"
    cat /sys/fs/cgroup/memory.peak' _ "$c" > "$a/runs/final-$c" 2>&1
  echo "$c"
  tail -9 "$a/runs/final-$c"
done
