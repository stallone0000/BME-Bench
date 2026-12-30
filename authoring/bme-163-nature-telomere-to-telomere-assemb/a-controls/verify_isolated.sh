#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$(dirname "$here")")
task="$here/../../../tasks/$id"
out="$here/repair-results/${1:?provide new label}"
mkdir -p "$out"
test ! -e "$out/results.json"
# GB10 performance cores, still limited to two CPUs. Full cold generation.
docker run --rm --network none --gpus all --cpus=2 --cpuset-cpus=5-9,15-19 --memory=3g --memory-swap=3g \
    -v "$task/solution:/solution:ro" -v "$task/tests:/tests:ro" \
    -v "$here:/controls:ro" -v "$out:/logs/verifier" \
    "bmebench-a-$id:dev" bash -euc '
    /solution/solve.sh
    start=$SECONDS
    bash /tests/test.sh
    echo "$((SECONDS-start))" > /logs/verifier/seconds
    cat /sys/fs/cgroup/memory.peak > /logs/verifier/memory.peak
    test "$(cat /logs/verifier/reward.txt)" = 1.0
    python3 /controls/regression_repair.py
    python3 /workspace/smoke/check_smoke.py
    ' > "$out/run.log" 2>&1
tail -4 "$out/run.log"
