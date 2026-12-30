#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
tag=bmebench-a-$id:r1
name=echo209-r1-$$
cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
mkdir -p "$a/results"
for c in "$@"; do
    tests=$t/tests
    install=$t/solution
    script=solve.sh
    code='python3 smoke.py; bash /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak'
    extra=()
    case "$c" in
        archive) code=${code#*; }; tests=$a/../../easy-pool/${id}__round-0/tests; install=$a/a-controls/r0_winner; script=install.sh;;
        fresh*) tests=$a/unseen;;
        dev*) ;;
        parity) extra=(-v "$a/upstream-repo:/original:ro" -v "$a/parity.py:/parity.py:ro"); code='python3 /parity.py';;
        rec*) tests=$a/calibration/recovery; extra=(-v "$a/recovery.py:/cal.py:ro"); code="python3 /cal.py"; if [[ $c == rec_* ]]; then install=$a/a-controls/${c#rec_}; script=install.sh; fi;;
        sweep*) tests=$a/calibration/final; extra=(-v "$a/sweep.py:/cal.py:ro"); code="python3 /cal.py";;
        cal*) tests=$a/calibration/v2; extra=(-v "$a/cal.py:/cal.py:ro"); code="python3 /cal.py"; if [[ $c == cal_* ]]; then install=$a/a-controls/${c#cal_}; script=install.sh; fi;;
        fault*) extra=(-v "$a/$c.py:/cal.py:ro"); code='python3 /cal.py';;
        *) install=$a/a-controls/$c; script=install.sh; code=${code#*; };;
    esac
    out=$a/results/$c
    mkdir -p "$out"
    echo "$c"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --name "$name" --network none --memory=3g --memory-swap=3g -v "$(realpath "$tests"):/tests:ro" -v "$install:/solution:ro" \
        -v "$out:/logs/verifier" -e PYTHONPATH=/workspace:/tests "${extra[@]}" "$tag" \
        bash -ec "sh /solution/$script; $code" 2>&1 | tee "$out/run.log"
done
