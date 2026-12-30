#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
kind=$1
src="$a/a-controls/$kind"
if [[ "$kind" == oracle* ]]; then src="$t/solution"; fi
mkdir -p "$a/repair"
tar -C "$t" -cf - tests | docker run -i --rm --pull never --network none --memory=3g --memory-swap=3g --cpus 2 \
    -v "$src:/solution:ro" "bmebench-a-$id:dev" bash -c '
    set -eu
    tar -C / -xf -
    if [[ "$1" == oracle_fresh* ]]; then sed -i "s/831071/831072/" /tests/cohort.py; fi
    if [[ "$1" == oracle_holdout* ]]; then
        sed -i "s|831071|831078 + replicate // 6|; /s,miss,f,e,q,d,b,a,h,risk = REGIMES/i\    replicate %= 6" /tests/cohort.py
        sed -i "s/for j in range(6)/for j in range(18)/" /tests/grade.py
    fi
    bash /solution/solve.sh
    if [[ "$1" == oracle* || "$1" == strong* || "$1" == decoupled* ]]; then python3 smoke.py; fi
    code=0
    bash /tests/test.sh || code=$?
    { cat /logs/verifier/results.json; echo; }
    echo status "$code"
    echo reward "$(cat /logs/verifier/reward.txt)"
    echo peak_bytes "$(cat /sys/fs/cgroup/memory.peak)"
' -- "$kind" 2>&1 | tee "$a/repair/$kind.log"
