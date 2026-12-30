#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
a=$(dirname "$here")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
out="$here/$1"
mkdir -p "$out"
candidate="$t/solution"
if [ "${2:-oracle}" != oracle ]; then candidate="$a/a-controls/$2"; fi
testdir="$t/tests"
if [ "${3:-dev}" != dev ]; then
    testdir="$here/$3-tests"
fi
docker run --rm --network none --cpus 2 --memory 4096m -v "$candidate:/solution:ro" -v "$testdir:/tests:ro" -v "$out:/logs/verifier" "bmebench-a-$id:dev" bash -ec '
bash /solution/solve.sh
time bash /tests/test.sh
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak || true
' 2>&1 | tee "$out/docker.log"
