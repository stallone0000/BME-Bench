#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
a=$(dirname "$here")
idb=$(basename "$a")
t=$(cd "$a/../../tasks/$idb" && pwd)
img="bmebench-a-${idb}:r2"

echo "=== Building $img ==="
docker build -t "$img" "$t/environment" > "$here/docker-build.log" 2>&1

echo "=== Public smoke check (starter) ==="
docker run --rm --cpus=2 --memory=3g --memory-swap=3g --network none "$img" /bin/sh /workspace/smoke.sh

echo "=== Public smoke check (solved) ==="
docker run --rm --cpus=2 --memory=3g --memory-swap=3g --network none -v "$t/solution:/solution:ro" "$img" /bin/sh -ec 'sh /solution/solve.sh && /workspace/smoke.sh'

run_case() {
    local suite=$1
    local name=$2
    local setup=/control/$name/solve.sh
    [[ $name == oracle* ]] && setup=/solution/solve.sh
    local data="$t/tests"
    [[ $suite == fresh ]] && data="$here/fresh_clean"
    mkdir -p "$here/${suite}-results"
    local dest="$here/${suite}-results/$name"
    echo "--- Running [$suite] $name ---"
    docker run --rm --cpus=2 --memory=3g --memory-swap=3g --network none \
        -v "$t/tests:/checks:ro" \
        -v "$data:/data:ro" \
        -v "$t/solution:/solution:ro" \
        -v "$a/a-controls:/control:ro" \
        "$img" bash -ec '
            cp -r /checks /tests
            cp /data/*.json /tests/
            bash "$1" >&2
            start=$(date +%s%N)
            bash /tests/test.sh >&2
            echo "elapsed_ns $(($(date +%s%N)-start))" >&2
            echo "peak_bytes $(cat /sys/fs/cgroup/memory.peak)" >&2
            echo "reward $(cat /logs/verifier/reward.txt)" >&2
            cat /logs/verifier/results.json
        ' -- "$setup" > "$dest.json" 2> "$dest.log"
    tail -3 "$dest.log"
}

for name in oracle1 oracle2 r1_winner r1_winner_adapted strong_competent_baseline decoupled_or_static standalone_bypass nop; do
    run_case final "$name"
done
for name in oracle1 oracle2; do
    run_case fresh "$name"
done
echo "=== ALL DOCKER RUNS COMPLETE ==="
