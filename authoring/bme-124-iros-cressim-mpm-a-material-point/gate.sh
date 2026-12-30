#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
cd "$a"
image=bmebench-a-$id:dev
suite=${SUITE:-dev}
checks=$t/tests
if [[ "$suite" == stress ]]; then checks=$a/repair/stress; fi
if [[ "$suite" == fresh ]]; then checks=$a/round2/fresh; fi
if [[ "$suite" == unseen ]]; then checks=$a/round2/unseen; fi
if [[ "$suite" == blind ]]; then checks=$a/round2/blind; fi
mkdir -p "round2/$suite-results"
run_one(){
    local name=$1
    local setup=/solution/solve.sh
    if [[ "$name" != oracle* ]]; then setup=/control/$name/solve.sh; fi
    local log=round2/$suite-results/$name
    docker run --rm --network none --memory=2800m --memory-swap=2800m --cpus=2 \
        -v "$checks:/checks:ro" -v "$a/round2/$suite-results:/save" -v "$t/solution:/solution:ro" -v "$a/a-controls:/control:ro" \
        "$image" bash -ec '
        cp -r /checks /tests
        "$1"
        start=$(date +%s%N)
        /tests/test.sh
        cp /logs/verifier/results.json "/save/$2.json"
        end=$(date +%s%N)
        echo "elapsed_ns $((end-start))"
        echo "peak_bytes $(cat /sys/fs/cgroup/memory.peak)"
        echo "reward $(cat /logs/verifier/reward.txt)"
        ' -- "$setup" "$name" > "$log.log" 2>&1
    echo "$name"
    tail -5 "$log.log"
}
if [[ $# -eq 0 ]]; then
    docker build --network none -t "$image" "$t/environment" >build.log 2>&1
    docker image inspect --format '{{.Id}} {{.Architecture}}' "$image" | tee image.log
    docker run --rm --network none --memory=2800m --cpus=2 "$image" ./smoke.sh | tee smoke.log
    set -- nop standalone_bypass decoupled_or_static strong_competent_baseline strong_b oracle1 oracle2
fi
for name in "$@"; do run_one "$name"; done
