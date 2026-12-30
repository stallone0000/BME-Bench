#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
src=$a/a-controls/$1
if [[ $1 == oracle ]]; then src=$t/solution; fi
out=$a/a-controls/$1/$2
mkdir -p "$out"
docker run --rm --network none --memory 4g --memory-swap 4g --cpus 2 -v "$src:/root/install:ro" -v "$t/tests:/root/source:ro" -v "$out:/root/receipts" -e KEY="${3:-}" "bmebench-a-$id:r1" bash -ec '
mkdir /solution; cp /root/install/*.py /solution/ 2>/dev/null || true; cp /root/install/solve.sh /solution/
cp -r /root/source /tests
if [[ -n "$KEY" ]]; then echo "$KEY" >/tests/seeds; fi
unset KEY
bash /solution/solve.sh
chmod 700 /solution
start=$(date +%s%N)
bash /tests/test.sh
echo verifier_nanoseconds $(( $(date +%s%N)-start ))
cp /logs/verifier/{reward.txt,results.json} /root/receipts/
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak' 2>&1 | tee "$out/run.log"
