#!/bin/bash
# Separate the timing measurement from deliberately competing control jobs.
source "$(dirname "$0")/docker-env.sh"
for mode in 81247531 21894637 55906132; do
    out="$base/runs/r2/timing-$mode"
    mkdir -p "$out"
    extra=()
    if [[ -n $mode ]]; then
        sed "s/^BASE_SEED = .*/BASE_SEED = $mode/" "$task/tests/workloads.py" > "$out/workloads.py"
        extra=(-v "$out/workloads.py:/tests/workloads.py:ro")
    fi
    (cd "$task" && sha256sum -c "$out/../frozen.sha256") > "$out/inputs.log"
    sha256sum -c "$out/../controls.sha256" >> "$out/inputs.log"
    cat /proc/loadavg > "$out/load.log"
    # Restrict eligibility to the high-capacity cluster, keeping the two CPU quota.
    container_run --cpuset-cpus=5-9,15-19 -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" \
        -v "$out:/logs/verifier" "${extra[@]}" "$tag" bash -ec '
        bash /solution/solve.sh
        cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpuset.cpus.effective
        cat /sys/fs/cgroup/cpu.stat
        start=$(date +%s%N)
        timeout 1200 bash /tests/test.sh
        echo elapsed_ns $(($(date +%s%N) - start))
        cat /sys/fs/cgroup/cpu.stat
        echo reward $(cat /logs/verifier/reward.txt)
        ' >"$out/run.log" 2>&1
    cat /proc/loadavg >> "$out/load.log"
    cat "$out/run.log"
done
