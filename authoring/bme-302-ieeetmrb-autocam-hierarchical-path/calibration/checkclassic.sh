#!/bin/bash
set -eu
id=bme-302-ieeetmrb-autocam-hierarchical-path
a=$(cd "$(dirname "$0")" && pwd)
t=$(realpath "$a/../../tasks/$id")
action=/solution/solve.sh
tests="$t/tests"
case "$1" in
  stress*) tests="$a/stress";;
  dev*) ;;
  *) action="/controls/strong_competent_baseline";;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -e PYTHONDONTWRITEBYTECODE=1 bmebench-a-$id:dev bash -c "set -eu; $action; /tests/test.sh; cat /sys/fs/cgroup/memory.peak; cat /logs/verifier/reward.txt" > "$a/$1.log" 2>&1
tail -5 "$a/$1.log"
