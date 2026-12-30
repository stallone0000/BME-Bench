#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
p="$a/a-controls/$1"
if [[ "$1" == oracle ]]; then p="$t/solution"; fi
dest="$a/r1/$2"
mkdir -p "$dest"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -r "$t/tests" "$tmp/"
if [[ -n ${3:-} ]]; then sed -i "s/^SEED = .*/SEED = $3/" "$tmp/tests/scans.py"; fi
tar -C "$tmp" -cf - tests | docker run --rm -i --cpus 2 --cpuset-cpus 5-9,15-19 --memory 4g --memory-swap 4g --network none -v "$p:/solution:ro" "bmebench-a-$id:r1" bash -ec '
tar -C / -xf -
bash /solution/solve.sh
start=$(date +%s%N)
bash /tests/test.sh
echo elapsed_ns $(($(date +%s%N)-start)) >&2
echo memory_bytes $(cat /sys/fs/cgroup/memory.peak) >&2
echo reward $(cat /logs/verifier/reward.txt) >&2
cat /logs/verifier/results.json' > "$dest/results.json" 2> "$dest/run.log"
cat "$dest/run.log"
