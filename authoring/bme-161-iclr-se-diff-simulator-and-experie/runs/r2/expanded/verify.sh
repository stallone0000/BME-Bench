#!/bin/bash
source "$(dirname "$0")/docker-env.sh"
if [[ $1 == build ]]; then
    docker build --network none -t "$tag" "$task/environment"
    exit
fi
for mode in "$@"; do
    install="bash /solution/solve.sh"
    extra=()
    out="$base/runs/r2/$mode"
    mkdir -p "$out"
    case "$mode" in
        pilot2|pilot4|pilot6|pilot8)
            sed "s/^BASE_SEED = .*/BASE_SEED = 1107835/" "$task/tests/workloads.py" > "$out/workloads.py"
            extra=(-v "$out/workloads.py:/tests/workloads.py:ro")
            ;;
        dev*|pilot*) ;;
        holdout*)
            sed "s/^BASE_SEED = .*/BASE_SEED = 90533271/" "$task/tests/workloads.py" > "$out/workloads.py"
            extra=(-v "$out/workloads.py:/tests/workloads.py:ro")
            ;;
        fresh*)
            sed "s/^BASE_SEED = .*/BASE_SEED = 73149286/" "$task/tests/workloads.py" > "$out/workloads.py"
            extra=(-v "$out/workloads.py:/tests/workloads.py:ro")
            ;;
        *) install="bash /controls/$mode.sh" ;;
    esac
    echo "running $mode"
    (cd "$task" && sha256sum -c "$out/../frozen.sha256") > "$out/inputs.log"
    sha256sum -c "$out/../controls.sha256" >> "$out/inputs.log"
    container_run -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" \
        -v "$base/a-controls:/controls:ro" -v "$out:/logs/verifier" "${extra[@]}" "$tag" bash -ec "
        $install
        start=\$(date +%s%N)
        timeout 1200 bash /tests/test.sh
        echo elapsed_ns \$((\$(date +%s%N) - start))
        echo peak_bytes \$(cat /sys/fs/cgroup/memory.peak)
        echo reward \$(cat /logs/verifier/reward.txt)
        " >"$out/run.log" 2>&1 || { tail -30 "$out/run.log"; exit 1; }
    tail -6 "$out/run.log"
done
