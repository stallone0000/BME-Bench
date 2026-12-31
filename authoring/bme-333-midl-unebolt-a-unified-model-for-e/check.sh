#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
t=$(dirname "$(dirname "$a")")/tasks/$(basename "$a")
tag=bmebench-a-$(basename "$a"):dev
for mode in "$@"; do
    extra=()
    case $mode in
        dev[12]) install=/solution/solve.sh ;;
        confirm[12]) install=/solution/solve.sh
            extra=(-v "$a/stress/confirm.py:/tests/verify.py:ro") ;;
        fresh[12]) install=/solution/solve.sh
            extra=(-v "$a/stress/verify.py:/tests/verify.py:ro") ;;
        *) install=/controls/$mode.sh ;;
    esac
    name=sql-bme333-$mode-$$
    trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --network none --name "$name" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "${extra[@]}" "$tag" bash -ec "start=\$SECONDS; $install; /tests/test.sh; echo time \$((SECONDS-start)); cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak" > "$a/$mode.log" 2>&1
    trap - EXIT
    tail -6 "$a/$mode.log"
done
