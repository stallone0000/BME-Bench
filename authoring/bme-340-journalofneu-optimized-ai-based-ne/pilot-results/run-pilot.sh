#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$PWD
id=${a##*/}
t=$(realpath "../../tasks/$id")
img="bmebench-a-$id:dev"
for name in "$@"; do
    case "$name" in
        dev*|fresh*|blind*) setup="/solution/solve.sh; python3 smoke.py" ;;
        *) setup="/controls/$name" ;;
    esac
    extra=()
    if [[ "$name" == blind* ]]; then
        extra=(-v "$a/blind_grade.py:/tests/grade.py:ro")
    elif [[ "$name" == fresh* ]]; then
        extra=(-v "$a/fresh_grade.py:/tests/grade.py:ro")
    fi
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --network=none --memory=3g --name "sql-340-${name//_/-}-$$" \
        -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "${extra[@]}" \
        "$img" bash -ec "$setup; start=\$SECONDS; /tests/test.sh; echo seconds \$((SECONDS-start)); echo peak \$(cat /sys/fs/cgroup/memory.peak); echo reward \$(cat /logs/verifier/reward.txt)" \
        >"runs/$name.log" 2>&1
    echo "$name"
    tail -7 "runs/$name.log"
done
