#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(realpath ..)
id=$(basename "$a")
t=$(realpath "../../../tasks/$id")
run=$1
src=${2:-$t/solution}
suite=${3:-$t/tests}
mkdir -p "$run"
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$src:/solution:ro" -v "$suite:/tests:ro" -v "$PWD/$run:/logs/verifier" bmebench-a-$id:dev bash -ec '
bash /solution/solve.sh
time bash /tests/test.sh
cat /sys/fs/cgroup/memory.peak
cat /logs/verifier/reward.txt' >"$run/log" 2>&1
