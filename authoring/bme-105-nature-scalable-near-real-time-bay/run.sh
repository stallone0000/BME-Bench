#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
testdir="$t/tests"
solver="$a/a-controls/$1"
if [[ "$1" == oracle* ]]; then solver="$t/solution"; fi
docker run --rm --cpus=2 --memory=3g --memory-swap=3g --network none \
  -v "$testdir:/tests:ro" -v "$solver:/solution:ro" "bmebench-a-$id:dev" \
  bash -ec '/solution/solve.sh; bash /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak' | tee "$a/$1.log"
