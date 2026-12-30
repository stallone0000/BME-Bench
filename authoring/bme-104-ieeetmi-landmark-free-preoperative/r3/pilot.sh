#!/bin/bash
set -euo pipefail
id=bme-104-ieeetmi-landmark-free-preoperative
a=$PWD/authoring/$id
t=$PWD/tasks/$id
tag=bmebench-a-$id:dev
mode=$1
label=${2:-$mode}
seed=${3:-385021}
path=$a/a-controls/$mode
apply=run.sh
if [[ $mode == oracle ]]; then path=$t/solution; apply=solve.sh; fi
out="$a/r3/$label"
tar -C "$a/r3/pilot" -cf - tests | docker run --rm -i --network none --cpus 2 --memory 4g --memory-swap 4g -v "$path:/apply:ro" -e SEED="$seed" -e APPLY="$apply" "$tag" bash -ec '
    tar -C / -xf -
    if [[ "$SEED" != 385021 ]]; then sed -i "s/^SEED = 385021$/SEED = $SEED/" /tests/views.py; fi
    grep -x "SEED = $SEED" /tests/views.py >&2
    unset SEED
    start=$(date +%s%N)
    bash /apply/$APPLY >&2
    bash /tests/test.sh >&2
    echo elapsed_ms=$(( ($(date +%s%N)-start) / 1000000 )) >&2
    echo peak_bytes=$(cat /sys/fs/cgroup/memory.peak) >&2
    echo reward=$(cat /logs/verifier/reward.txt) >&2
    cat /logs/verifier/results.json
' > "$out.json" 2> "$out.log"
tail -5 "$out.log"
