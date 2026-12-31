#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
cd "$a"
mkdir -p runs
for label in "$@"; do
    extra=()
    init="bash /solution/solve.sh"
    case "$label" in
        blind*|stress*)
            origin=18021964
            if [[ $label == stress* ]]; then origin=9587046; fi
            sed "s/main(671315 if/main($origin if/" "$t/tests/verify.py" > runs/blind.py
            extra=(-v "$a/runs/blind.py:/tests/verify.py:ro")
            ;;
        dev1) init="$init && python3 smoke.py";;
        dev2) ;;
        *) init="bash /controls/$label.sh";;
    esac
    echo "$label"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name sql-a325 -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "${extra[@]}" "bmebench-a-$id:dev" bash -ec "$init
        TIMEFORMAT='verify %R'
        time bash /tests/test.sh
        echo peak \$(cat /sys/fs/cgroup/memory.peak)
        echo reward \$(cat /logs/verifier/reward.txt)" > "runs/$label.log" 2>&1
    tail -6 "runs/$label.log"
done
