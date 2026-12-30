#!/bin/bash
set -euo pipefail
r=$(dirname "$(realpath "$0")")
a=$(dirname "$r")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
kind=$1
src="$a/a-controls/$kind"
if [[ "$kind" == oracle ]]; then src="$t/solution"; fi
mkdir -p "$r/logs"
docker run --rm --pull never --network none --memory 4g --memory-swap 4g --cpus 2 \
    -v "$src:/solution:ro" -v "$t/tests:/src:ro" "bmebench-a-$id:r1" bash -ec '
    cp -r /src /tests
    if [[ -n "$1" ]]; then sed -i "s/^SEED = .*/SEED = $1/" /tests/cohort.py; fi
    if [[ -n "$2" ]]; then sed -i "s/^REPS = .*/REPS = $2/" /tests/cohort.py; fi
    bash /solution/solve.sh
    if [[ "$3" != nop && "$3" != standalone_bypass ]]; then python3 smoke.py; fi
    bash /tests/test.sh
    cat /logs/verifier/results.json
    echo reward "$(cat /logs/verifier/reward.txt)"
    echo peak_bytes "$(cat /sys/fs/cgroup/memory.peak)"
' -- "${3:-}" "${4:-}" "$kind" >"$r/logs/$2.log" 2>&1 || { tail -c 1400 "$r/logs/$2.log"; exit 1; }
tail -c 850 "$r/logs/$2.log"
