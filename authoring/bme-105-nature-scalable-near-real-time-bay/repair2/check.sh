#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
a=$PWD
id=$(basename "$a")
t=$(realpath "../../tasks/$id")
solver="$a/a-controls/$1"
if [[ $1 == oracle* ]];then solver="$t/solution";fi
out="$a/repair2/${2:-$1}"
mkdir -p "$out"
time docker run --rm --network none --cpus=2 --memory=3g --memory-swap=3g -v "$t/tests:/tests:ro" -v "$solver:/solution:ro" -v "$out:/logs/verifier" "bmebench-a-$id:dev" bash -ec '/solution/solve.sh; bash /tests/test.sh; cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak' > "$out/run.log" 2>&1
cat "$out/reward.txt"
