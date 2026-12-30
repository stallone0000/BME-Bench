#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
cd "$a"
image=bmebench-a-$id:dev
run_one(){
    local name=$1
    local setup=/solution/solve.sh
    if [[ "$name" != oracle* ]]; then setup=/control/$name/solve.sh; fi
    docker run --rm --network none --memory=2800m --memory-swap=2800m --cpus=2 \
        -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/control:ro" \
        "$image" bash -ec '
        "$1"
        start=$(date +%s%N)
        /tests/test.sh
        end=$(date +%s%N)
        echo "elapsed_ns $((end-start))"
        echo "peak_bytes $(cat /sys/fs/cgroup/memory.peak)"
        echo "reward $(cat /logs/verifier/reward.txt)"
        ' -- "$setup" > "$name.log" 2>&1
    echo "$name"
    tail -5 "$name.log"
}
if [[ $# -eq 0 ]]; then
    docker build --network none -t "$image" "$t/environment" >build.log 2>&1
    docker image inspect --format '{{.Id}} {{.Architecture}}' "$image" | tee image.log
    docker run --rm --network none --memory=2800m --cpus=2 "$image" ./smoke.sh | tee smoke.log
    set -- nop standalone_bypass decoupled_or_static strong_competent_baseline oracle1 oracle2
fi
for name in "$@"; do run_one "$name"; done
