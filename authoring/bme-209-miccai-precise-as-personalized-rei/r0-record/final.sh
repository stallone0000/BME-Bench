#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
tag=bmebench-a-$id:dev
mkdir -p "$a/final-results"
for c in "$@"; do
    tests=$t/tests
    case "$c" in
        fresh*) tests=$a/unseen; install=$t/solution; script=solve.sh;;
        dev*) install=$t/solution; script=solve.sh;;
        *) install=$a/a-controls/$c; script=install.sh;;
    esac
    echo "$c"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --network none --memory=3g --memory-swap=3g -v "$tests:/tests:ro" -v "$install:/solution:ro" "$tag" \
        bash -ec "/solution/$script; if [ '$script' = solve.sh ]; then python3 smoke.py; fi; time /tests/test.sh; echo reward; cat /logs/verifier/reward.txt; echo peak_bytes; cat /sys/fs/cgroup/memory.peak" 2>&1 | tee "$a/final-results/$c.log"
done
