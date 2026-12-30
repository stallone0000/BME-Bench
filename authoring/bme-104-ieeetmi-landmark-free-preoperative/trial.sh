#!/bin/bash
set -euo pipefail
id=bme-104-ieeetmi-landmark-free-preoperative
a="authoring/$id"
t="tasks/$id"
for item in "$@"; do
    path="$PWD/$a/a-controls/$item"
    apply=/apply/run.sh
    if [[ "$item" == oracle* ]]; then path="$PWD/$t/solution"; apply=/apply/solve.sh; fi
    tar -C "$t" -cf - tests | docker run --rm -i --network none --cpus 2 --memory 3g --memory-swap 3g -v "$path:/apply:ro" "bmebench-a-$id:dev" bash -ec '
        tar -xf - -C /
        start=$(date +%s%N)
        '"$apply"'
        bash /tests/test.sh
        cat /logs/verifier/results.json; echo
        echo elapsed_ms=$(( ($(date +%s%N)-start) / 1000000 ))
        echo peak_bytes=$(cat /sys/fs/cgroup/memory.peak)
        echo reward=$(cat /logs/verifier/reward.txt)
    ' > "$a/$item.txt" 2>&1
    echo "$item"
    tail -9 "$a/$item.txt"
done
