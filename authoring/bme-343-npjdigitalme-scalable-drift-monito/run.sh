#!/bin/bash
set -euo pipefail
id=bme-343-npjdigitalme-scalable-drift-monito
a="authoring/$id"
t="tasks/$id"
mkdir -p "$a/results"
run_case() {
    local label=$1 cmd=$2
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g \
        -v "$PWD/$a/a-controls:/controls:ro" -v "$PWD/$t/tests:/tests:ro" -v "$PWD/$t/solution:/solution:ro" \
        "bmebench-a-$id:dev" bash -ec "$cmd
        echo reward \$(cat /logs/verifier/reward.txt)
        if test -f /sys/fs/cgroup/memory.peak; then echo peak \$(cat /sys/fs/cgroup/memory.peak); fi" \
        > "$a/results/$label.log" 2>&1
    echo "$label"; tail -6 "$a/results/$label.log"
}
for case in "$@"; do
    case "$case" in
        dev*) run_case "$case" 'bash /solution/solve.sh && python3 smoke.py && bash /tests/test.sh';;
        unseen*) run_case "$case" 'bash /solution/solve.sh && mkdir -p /logs/verifier && python3 -I /controls/stress.py && echo 1.0 >/logs/verifier/reward.txt';;
        blind*) run_case "$case" 'bash /solution/solve.sh && mkdir -p /logs/verifier && python3 -I /controls/blind.py && echo 1.0 >/logs/verifier/reward.txt';;
        *) run_case "$case" "bash /controls/$case.sh && bash /tests/test.sh";;
    esac
done
