#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
name=$1
p="$a/a-controls/$name"
if [[ $name == oracle* ]]; then p="$t/solution"; fi
cd "$t"
tar -cf - tests | docker run --rm -i --cpus 2 --memory 2800m --memory-swap 2800m --network none -v "$p:/solution:ro" "bmebench-a-$id:dev" bash -ec '
tar -C / -xf -
bash /solution/solve.sh
start=$(date +%s%N)
bash /tests/test.sh
echo elapsed_ns $(($(date +%s%N)-start))
echo memory_bytes $(cat /sys/fs/cgroup/memory.peak)
cat /logs/verifier/results.json; echo
echo reward $(cat /logs/verifier/reward.txt)' 2> "$a/repair/$name.stderr" | awk -v file="$a/repair/$name.json" '/^\{"counts"/ {print > file; next} {print}' | tee "$a/$name.log"
