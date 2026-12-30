#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
src=$a/a-controls/$1
if [[ $1 == oracle* ]]; then src=$t/solution; fi
docker run --rm --network none --memory 2800m --memory-swap 2800m --cpus 2 -v "$src:/solution:ro" -v "${suite:-$t/tests}:/source:ro" "bmebench-a-$id:dev" bash -ec '
cp -r /source /tests
bash /solution/solve.sh
if [[ -f /solution/smoke ]]; then python3 smoke.py; fi
start=$(date +%s%N)
bash /tests/test.sh
echo verifier_nanoseconds $(( $(date +%s%N)-start ))
echo RESULT; cat /logs/verifier/results.json; echo; cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak' 2>&1 | tee "$a/optical/release/$1.log"
