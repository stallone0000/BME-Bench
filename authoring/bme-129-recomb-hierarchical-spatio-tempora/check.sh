#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
src="$a/a-controls/$1"
if [ "$1" = solution ]; then src="$t/solution"; fi
docker run --rm --network none --cpus=2 --memory=3g -v "$t/tests:/tests:ro" -v "$src:/solution:ro" bmebench-a-$id:dev bash -ec '
/solution/solve.sh
start=$(date +%s%N)
/tests/test.sh
echo elapsed_ms $((($(date +%s%N)-start)/1000000))
echo memory_peak $(cat /sys/fs/cgroup/memory.peak)
echo reward $(cat /logs/verifier/reward.txt)'
