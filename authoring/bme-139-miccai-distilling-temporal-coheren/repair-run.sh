#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
out=$a/repair-logs/$1
mkdir -p "$out"
docker run --rm --network none --memory 3g --cpus 2 -v "${3:-$t/tests}:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$out:/logs/verifier" bmebench-a-$id:dev bash -ec '
if [ "$1" = oracle ]; then /solution/solve.sh; else /controls/"$1"/apply.sh; fi
start=$SECONDS
bash /tests/test.sh
echo "reward $(cat /logs/verifier/reward.txt)"
echo "seconds $((SECONDS-start)) peak $(cat /sys/fs/cgroup/memory.peak)"
' _ "$2" > "$out/run.log" 2>&1
cat "$out/run.log" |tail -3
