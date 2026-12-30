#!/bin/bash
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
T=$(cd "$A/../../tasks/$(basename "$A")" && pwd)
I=bmebench-a-$(basename "$A"):dev
mkdir -p "$A/runs"
docker build --network none -t "$I" "$T/environment"
for variant in "$@"; do
    solution=$A/a-controls/$variant
    if [[ $variant == oracle* ]]; then solution=$T/solution; fi
    echo "$variant"
    docker run --rm --cpus=2 --memory=3g --memory-swap=3g --network none \
      -v "$T/tests:/tests:ro" -v "$solution:/solution:ro" "$I" sh -ec '
        /solution/solve.sh
        start=$(date +%s%N)
        /tests/test.sh
        end=$(date +%s%N)
        echo "verify_ns=$((end-start))"
        echo peak_bytes=$(cat /sys/fs/cgroup/memory.peak)
        echo reward=$(cat /logs/verifier/reward.txt)
        cat /logs/verifier/results.json' > "$A/runs/$variant.log" 2>&1
    tail -n 5 "$A/runs/$variant.log" | cut -c1-115
done
