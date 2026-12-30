#!/bin/bash
set -euo pipefail
A="$(cd "$(dirname "$0")" && pwd)"
T="$(cd "$A/../../tasks/$(basename "$A")" && pwd)"
tag=bmebench-a-bme-203-naturemedici-clinical-usability-of:r1
name="a203-r1-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
for job in "$@"; do
    args=()
    case "$job" in
        fresh*) args=(-v "$A/r1-logs/fresh_populations.py:/tests/populations.py:ro"); code=/solution/solve.sh ;;
        dev*|pilot*) code=/solution/solve.sh ;;
        r0_winner) code=/controls/r0_winner/install ;;
        *) code="/controls/$job" ;;
    esac
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory=3g --memory-swap=3g \
        -v "$T/solution:/solution:ro" -v "$T/tests:/tests:ro" \
        -v "$A/a-controls:/controls:ro" "${args[@]}" "$tag" bash -ec '
        "$1"
        python3 smoke.py
        time /tests/test.sh
        cat /logs/verifier/results.json
        echo reward "$(cat /logs/verifier/reward.txt)"
        echo peak_bytes "$(cat /sys/fs/cgroup/memory.peak)"
        ' run "$code" 2>&1 | tee "$A/r1-logs/$job.log"
done
