#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
control=$1
seed=$2
name=$3
if [ "$control" = oracle ]; then cmd=/solution/solve.sh; else cmd="/controls/$control.sh"; fi
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "bmebench-a-$id:dev" bash -c "$cmd && bash /tests/test.sh $seed && cat /logs/verifier/reward.txt && cat /sys/fs/cgroup/memory.peak" > "$a/results/$name.log" 2>&1
tail -7 "$a/results/$name.log"
