#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$PWD/../../tasks/$id
whichcase=${1:-oracle}
src=$PWD/a-controls/$whichcase
if [[ $whichcase == oracle ]]; then src=$t/solution; fi
out=$PWD/repair/${2:-$whichcase}
mkdir -p "$out"
time docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g --gpus all -v "$out:/logs/verifier" -v "$src:/solution:ro" -v "$t/tests:/tests:ro" bmebench-a-$id:dev bash -ec 'bash /solution/solve.sh; bash /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak'
