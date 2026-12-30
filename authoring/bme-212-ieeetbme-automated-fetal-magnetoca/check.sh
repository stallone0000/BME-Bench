#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=${a##*/}
t="$(dirname "$(dirname "$a")")/tasks/$id"
img=bmebench-a-$id:dev
for key in "$@"; do
  args=(-v "$t/tests:/tests:ro")
  if [[ $key == fresh* ]]; then args+=(-v "$a/fresh.py:/tests/grade.py:ro"); fi
  if [[ $key == fresh* || $key == dev* ]]; then
    args+=(-v "$t/solution:/solution:ro")
    entry=/solution/solve.sh
  else
    args+=(-v "$a/a-controls/$key:/control:ro")
    entry=/control/run.sh
  fi
  echo "$key"
  docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network=none --memory=3g --memory-swap=3g "${args[@]}" "$img" bash -ec "
   start=\$(date +%s%N)
   $entry
   /tests/test.sh
   echo elapsed_ns \$((\$(date +%s%N)-start))
   echo peak_bytes \$(cat /sys/fs/cgroup/memory.peak)
   cat /logs/verifier/reward.txt" > "$a/$key.log" 2>&1
  tail -4 "$a/$key.log"
done
