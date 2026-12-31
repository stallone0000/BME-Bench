#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$PWD
id=${a##*/}
t=$(realpath "../../tasks/$id")
img=bmebench-a-$id:dev
for mode in "$@"; do
  tests=$t/tests
  case "$mode" in
    unseen*) tests=$a/unseen; action='bash /solution/solve.sh; python3 smoke.py' ;;
    oracle*) action='bash /solution/solve.sh; python3 smoke.py' ;;
    *) action="bash /controls/$mode.sh" ;;
  esac
  docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g \
    --name "sql-316-$mode-$$" -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "$img" bash -ec \
    "$action; time bash /tests/test.sh; echo reward \$(cat /logs/verifier/reward.txt); echo peak \$(cat /sys/fs/cgroup/memory.peak)" > "$a/$mode.log" 2>&1
  echo "$mode"
  tail -8 "$a/$mode.log"
done
