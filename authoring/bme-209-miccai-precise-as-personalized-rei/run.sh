#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
tag=bmebench-a-$id:r2
name=sql-echo209-r2-$$
cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
for c in "$@"; do
    tests=$a/dev-verifier
    install=$t/solution
    script=solve.sh
    code='bash /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak'
    extra=()
    case "$c" in
        archive) tests=$a/../../easy-pool/${id}__round-1/tests; install=$a/a-controls/r1_winner; script=install.sh;;
        fresh*) tests=$a/unseen;;
        dev*) code="python3 smoke.py; $code";;
        parity) extra=(-v "$a/upstream-repo:/original:ro" -v "$a/parity.py:/parity.py:ro"); code='python3 /parity.py';;
        fault) extra=(-v "$a/fault.py:/fault.py:ro"); code="python3 /fault.py";;
        cal*) extra=(-v "$a/cal.py:/cal.py:ro"); code="python3 /cal.py";;
        *) install=$a/a-controls/$c; script=install.sh;;
    esac
    out=$a/results/$c
    mkdir -p "$out"
    echo "$c"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --name "$name" --network none --memory=4g --memory-swap=4g -v "$(realpath "$tests"):/tests:ro" -v "$install:/solution:ro" \
        -v "$out:/logs/verifier" -e PYTHONPATH=/workspace:/tests "${extra[@]}" "$tag" \
        bash -ec "sh /solution/$script; $code" 2>&1 | tee "$out/run.log"
done
