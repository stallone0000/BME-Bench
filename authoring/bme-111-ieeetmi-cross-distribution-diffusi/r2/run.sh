#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
p=$a/a-controls/$1
if [[ $1 == oracle ]]; then p=$t/solution; elif [[ -d $PWD/$1 ]]; then p=$PWD/$1; fi
out=$PWD/$2
mkdir -p "$out"
docker run --rm --network none --cpus 2 --cpuset-cpus 5-9,15-19 --memory 3g --memory-swap 3g -v "$t/tests:/hidden:ro" -v "$p:/solution:ro" -v "$out:/logs" bmebench-a-$id:dev bash -ec '
cp -r /hidden /tests
if [[ -n $1 ]]; then sed -i "s/603710+/$1+/" /tests/scans.py; fi
sha256sum /tests/scans.py
bash /solution/solve.sh
bash /tests/test.sh
cat /sys/fs/cgroup/memory.peak
cat /logs/verifier/reward.txt' -- "${3:-}" >"$out/run.log" 2>&1
cat "$out/run.log"
