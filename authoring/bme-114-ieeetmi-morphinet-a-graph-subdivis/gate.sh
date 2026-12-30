#!/bin/bash
set -euo pipefail
A=$(dirname "$(realpath "$0")")
id=${A##*/}
T=$A/../../tasks/$id
image=bmebench-a-$id:dev
mkdir -p "$A/runs"
docker build --network=none -q -t "$image" "$T/environment" | tee "$A/runs/image"
docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 \
    -v "$T/tests:/tests:ro" -v "$A/registration_check.py:/check.py:ro" "$image" \
    bash -ec 'python3 smoke.py; PYTHONPATH=/workspace:/tests python3 /check.py' | tee "$A/runs/registration.log"
for which in ${@:-nop standalone_bypass decoupled_or_static strong_competent_baseline independent_quadratic independent_cubic independent_quartic oracle1 oracle2}; do
    if [[ "$which" == oracle* ]]; then
        v="$T/solution:/solution:ro"
        apply=/solution/solve.sh
    else
        v="$A/a-controls/$which:/control:ro"
        apply=/control/apply.sh
    fi
    echo "$which"
    docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 \
        -v "$T/tests:/tests:ro" -v "$v" "$image" bash -euc '
        bash "$1"
        start=$(date +%s%N)
        bash /tests/test.sh
        end=$(date +%s%N)
        cat /logs/verifier/results.json; echo
        echo "elapsed_ms $(((end-start)/1000000))"
        echo "memory_peak_bytes $(cat /sys/fs/cgroup/memory.peak)"
        echo "reward $(cat /logs/verifier/reward.txt)"
        ' _ "$apply" > "$A/runs/$which.log" 2>&1
    tail -5 "$A/runs/$which.log"
done
