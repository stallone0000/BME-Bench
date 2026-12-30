#!/bin/bash
set -euo pipefail
r=$(dirname "$(realpath "$0")")
a=$(dirname "$r")
id=$(basename "$a")
root=$(dirname "$(dirname "$a")")
t=$root/tasks/$id
kind=$1
src=$a/a-controls/$kind
if [[ $kind == oracle ]]; then src=$t/solution; fi
if [[ $2 == archive ]]; then t=$root/easy-pool/${id}__round-1; fi
docker run --rm --pull never --network none --memory 4g --memory-swap 4g --cpus 2 \
    -v "$src:/solution:ro" -v "$t/tests:/src:ro" "bmebench-a-$id:r2" bash -ec '
    cp -r /src /tests
    if [[ -n "$1" ]]; then sed -i "s/^SEED = .*/SEED = $1/" /tests/generate.py; fi
    bash /solution/solve.sh
    if [[ "$2" != nop && "$2" != standalone_bypass ]]; then python3 smoke.py; fi
    start=$(date +%s%N)
    bash /tests/test.sh
    echo "wall_ns $(($(date +%s%N)-start))"
    cat /logs/verifier/results.json
    echo
    echo reward "$(cat /logs/verifier/reward.txt)"
    echo peak_bytes "$(cat /sys/fs/cgroup/memory.peak)"
' -- "${3:-}" "$kind" >"$r/logs/$2.log" 2>&1 || { tail -c 1400 "$r/logs/$2.log"; exit 1; }
head -c 650 "$r/logs/$2.log"; echo; tail -c 320 "$r/logs/$2.log"
