#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
id=${PWD##*/}
t="$(realpath ../../tasks/"$id")"
tag=bmebench-a-$id:dev
mkdir -p logs
for test in "$@"; do
  extra=()
  case "$test" in
    fresh*) extra=(-v "$a/stress.py:/tests/verify.py:ro"); action=/solution/solve.sh;;
    dev*|trial*) action=/solution/solve.sh;;
    *) action=/controls/$test/run.sh;;
  esac
  echo "start $test $(date -u)"
  docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "sql-259-$test" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "${extra[@]}" "$tag" bash -eu -c '
    bash "$1"
    start=$SECONDS
    bash /tests/test.sh
    echo wall=$((SECONDS-start)) peak=$(cat /sys/fs/cgroup/memory.peak) reward=$(cat /logs/verifier/reward.txt)
  ' bash "$action" > "logs/$test.log" 2>&1
  tail -1 "logs/$test.log"
done
