#!/bin/bash
set -euo pipefail
id=bme-113-cell-perturb-multimodal-a-platform
a=$PWD/authoring/$id
t=$PWD/tasks/$id
img=bmebench-a-$id:dev
for which in nop standalone_bypass decoupled_or_static strong_competent_baseline oracle1 oracle2; do
    if [[ $which == oracle* ]]; then
        mount="$t/solution:/solution:ro"
        entry=/solution/solve.sh
    else
        mount="$a/a-controls:/controls:ro"
        entry=/controls/$which/run.sh
    fi
    docker run --rm --network none --memory=3g --memory-swap=3g --cpus=2 -v "$a/repair/$which.logs:/logs/verifier" -v "$mount" -v "$t/tests:/tests:ro" "$img" bash -ec "
       bash '$entry'
       start=\$(date +%s%N)
       /tests/test.sh
       echo wall_ns \$((\$(date +%s%N)-start))
       echo peak_bytes \$(cat /sys/fs/cgroup/memory.peak)
       echo reward \$(cat /logs/verifier/reward.txt)
    " > "$a/repair/$which" 2>&1
    echo "$which"
    tail -n 3 "$a/repair/$which"
done
