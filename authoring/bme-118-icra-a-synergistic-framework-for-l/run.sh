#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
which=$1
src=$a/a-controls/$which
if [[ "$which" = oracle* ]]; then src=$t/solution; fi
tar -c --owner=0 --group=0 --numeric-owner --mtime='@0' -C "$t" tests -C "$src" --transform='s,^\.,solution,' . |
docker run --rm -i --cpus=2 --memory=3g --memory-swap=3g --network none bmebench-a-$id:dev bash -ec '
    tar -xf - -C /
    chmod 700 /tests /solution
    bash /solution/solve.sh
    time bash /tests/test.sh
    cat /logs/verifier/results.json
    echo reward $(cat /logs/verifier/reward.txt)
    echo peak $(cat /sys/fs/cgroup/memory.peak)
  ' 2>&1 | tee "$a/$which.log"
