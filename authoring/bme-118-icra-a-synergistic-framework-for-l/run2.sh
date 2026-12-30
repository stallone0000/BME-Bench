#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
base=$(dirname "$(dirname "$a")")
t=$base/tasks/$id
which=$1
name=${2:-$which}
src=$a/a-controls/$which
if [[ "$which" = oracle* ]]; then src=$t/solution; fi
if [[ "$name" = replay1 ]]; then t=$base/easy-pool/${id}__round-1; fi
mkdir -p "$a/r2/$name"
tar -c --owner=0 --group=0 --numeric-owner --mtime='@0' -C "$t" tests -C "$src" --transform='s,^\.,solution,' . |
docker run --rm -i ${PAIR:+--cpuset-cpus="$PAIR"} --cpus=2 --memory=3g --memory-swap=3g --network none bmebench-a-$id:r2 bash -ec '
    tar -xf - -C /
    if [[ -n "$1" ]]; then sed -i "s/^SEED = .*/SEED = $1/" /tests/plant.py; fi
    chmod 700 /tests /solution
    TIMEFORMAT="seconds %3R"
    { time {
        bash /solution/solve.sh
        python3 smoke.py
        bash /tests/test.sh
    } ; } 2>&1
    cat /logs/verifier/results.json
    echo
    echo reward $(cat /logs/verifier/reward.txt)
    echo peak $(cat /sys/fs/cgroup/memory.peak)
  ' _ "${3:-}" 2>&1 | tee "$a/r2/$name/run.log"
sed -n '/^{/,/^}/p' "$a/r2/$name/run.log" > "$a/r2/$name/results.json"
