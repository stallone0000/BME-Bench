#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
t=$(dirname "$(dirname "$a")")/tasks/$(basename "$a")
mode=$1
tests=${2:-$t/tests}
docker run --rm --network none --memory 3g --cpus 2 -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" bmebench-a-$(basename "$a"):dev bash -ec '
if [ "$1" = oracle ]; then /solution/solve.sh; else /controls/"$1"/apply.sh; fi
start=$SECONDS
bash /tests/test.sh
echo "reward $(cat /logs/verifier/reward.txt)"
echo "seconds $((SECONDS-start)) peak $(cat /sys/fs/cgroup/memory.peak)"
' _ "$mode"
