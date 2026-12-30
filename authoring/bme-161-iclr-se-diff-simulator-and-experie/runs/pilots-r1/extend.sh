#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
id=bme-161-iclr-se-diff-simulator-and-experie
task=$(realpath "../../tasks/$id")
tag="bmebench-a-$id:r1"
if [[ $1 == build ]]; then
    docker build --network none -t "$tag" "$task/environment"
    exit
fi
for mode in "$@"; do
    install="bash /solution/solve.sh"
    extra=()
    out="$base/runs/pilots-r1/$mode"
    mkdir -p "$out"
    case "$mode" in
        dev*|pilot*) ;;
        fresh*|extra*)
            seed=67014983; if [[ "$mode" = extra* ]]; then seed=8429137; fi
            sed "s/^BASE_SEED = .*/BASE_SEED = $seed/;s/SUBJECTS_PER_REGIME = 36/SUBJECTS_PER_REGIME = 12/;s/BASE_SEED, regime_idx, subject_idx\]/BASE_SEED, regime_idx, subject_idx+36]/" "$task/tests/workloads.py" > "$out/workloads.py"
            extra=(-v "$out/workloads.py:/tests/workloads.py:ro")
            ;;
        *) install="bash /controls/$mode.sh" ;;
    esac
    echo "running $mode"
    docker run --rm --network none --cpus 2 --memory=4g --memory-swap=4g \
        -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" \
        -v "$base/a-controls:/controls:ro" -v "$out:/logs/verifier" "${extra[@]}" "$tag" bash -ec "
        $install
        start=\$(date +%s%N)
        timeout 600 bash /tests/test.sh
        echo elapsed_ns \$((\$(date +%s%N) - start))
        echo peak_bytes \$(cat /sys/fs/cgroup/memory.peak)
        echo reward \$(cat /logs/verifier/reward.txt)
        " >"$out/run.log" 2>&1 || { tail -30 "$out/run.log"; exit 1; }
    tail -6 "$out/run.log"
done
