#!/bin/bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
id=bme-161-iclr-se-diff-simulator-and-experie
task=$(cd "$base/../../tasks/$id" && pwd)
tag="bmebench-a-$id:dev"
cd "$base"
if [[ "$1" = build ]]; then
    docker build --network none -t "$tag" "$task/environment"
    exit
fi
for mode in "$@"; do
    extra=()
    install="bash /solution/solve.sh"
    case "$mode" in
        dev*) ;;
        fresh*|blind*)
            # Independent subject stream. All generator/metric code is identical.
            tmp=$(mktemp)
            stream=619043872
            if [[ "$mode" = blind* ]]; then stream=93102847; fi
            sed "s/^SEED = 218493\$/SEED = $stream/" "$task/tests/grade.py" > "$tmp"
            extra=(-v "$tmp:/tests/grade.py:ro")
            ;;
        *) install="bash /controls/$mode.sh" ;;
    esac
    echo "running $mode"
    docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g \
        -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" \
        -v "$base/a-controls:/controls:ro" "${extra[@]}" "$tag" bash -ec "
        $install
        start=\$(date +%s%N)
        bash /tests/test.sh
        echo elapsed_ns \$((\$(date +%s%N) - start))
        echo peak_bytes \$(cat /sys/fs/cgroup/memory.peak)
        echo reward \$(cat /logs/verifier/reward.txt)
        " >"runs/$mode.log" 2>&1
    if [[ "$mode" == fresh* || "$mode" == blind* ]]; then rm "$tmp"; fi
    tail -3 "runs/$mode.log"
done
