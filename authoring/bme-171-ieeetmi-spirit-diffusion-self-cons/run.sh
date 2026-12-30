#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$a/../../tasks/$id"
name=$1
case "$name" in
oracle*) script=/solution/solve.sh ;;
*) script=/controls/$name.sh ;;
esac
suite="$t/tests"
if [[ "$name" == *fresh* ]]; then
    suite="$a/fresh"
fi
docker run --rm --network none --cpus 2 --memory 2800m --memory-swap 2800m \
     -v "$suite:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" \
     bmebench-a-$id:dev bash -ec "bash $script; bash /tests/test.sh; cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak" >"$a/logs/$name.log" 2>&1
tail -3 "$a/logs/$name.log" |cut -c1-80
