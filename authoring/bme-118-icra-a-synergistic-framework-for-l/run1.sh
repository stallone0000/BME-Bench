#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
which=$1
name=${2:-$which}
src=$a/a-controls/$which
if [[ "$which" = oracle* ]]; then src=$t/solution; fi
tar -c --owner=0 --group=0 --numeric-owner --mtime='@0' -C "$t" tests -C "$src" --transform='s,^\.,solution,' . |
docker run --rm -i ${PAIR:+--cpuset-cpus="$PAIR"} --cpus=2 --memory=3g --memory-swap=3g --network none bmebench-a-$id:r1 bash -ec '
    tar -xf - -C /
    if [[ -n "$1" ]]; then sed -i "s/^SEED = .*/SEED = $1/" /tests/phantom.py; fi
    chmod 700 /tests /solution
    bash /solution/solve.sh
    time bash /tests/test.sh
    cat /logs/verifier/results.json
    echo reward $(cat /logs/verifier/reward.txt)
    echo peak $(cat /sys/fs/cgroup/memory.peak)
  ' _ "${3:-}" 2>&1 | tee "$a/r1/$name.log"
