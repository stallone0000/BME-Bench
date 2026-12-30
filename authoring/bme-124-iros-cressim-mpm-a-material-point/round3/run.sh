#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
t=$PWD/../../../tasks/$id
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/../a-controls:/control:ro" -v "$PWD/$1:/tests:ro" -v "$t/solution:/solution:ro" bmebench-a-$id:dev bash -ec '
case "$1" in
oracle) /solution/solve.sh ;;
cauchy|strong|adapted|joint) cp /control/blind-core/* core/; cp /control/$1.cpp identify.cpp ;;
*) bash /control/$1/solve.sh >&2 ;;
esac
time /tests/test.sh >&2
cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak >&2
cat /logs/verifier/results.json' -- "$2" > "$1-$2${3-}.json" 2> "$1-$2${3-}.log"
