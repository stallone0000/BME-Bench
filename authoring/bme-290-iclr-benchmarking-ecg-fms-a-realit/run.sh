#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=${a##*/}
t=$(realpath "$a/../../tasks/$id")
image=bmebench-a-$id:dev
if [[ "$1" = build ]]; then
    exec docker build --network none -t "$image" "$t/environment"
fi
scenario=$1
suite=${2:-dev}
key=${3:-$scenario-$suite}
out=$a/repair
mkdir -p "$out"
extra=()
case "$suite" in
    dev) ;;
    fresh|pilot*)
        seed=$(cat "$out/$suite.seed")
        [[ "$seed" =~ ^[0-9]+$ ]]
        sed "s/master_seed=20261231/master_seed=$seed/" "$t/tests/phantom.py" > "$out/$key.py"
        grep -q "master_seed=$seed)" "$out/$key.py"
        extra+=(-v "$out/$key.py:/tests/phantom.py:ro")
        ;;
    *) exit 2 ;;
esac
if [[ "$scenario" = oracle || "$scenario" = checks ]]; then
    extra+=(-v "$t/solution:/solution:ro")
    action='bash /solution/solve.sh'
else
    extra+=(-v "$a/a-controls/$scenario:/control:ro")
    action='bash /control/run.sh'
fi
name=sql-290-$scenario-$suite-$$
cleanup() {
    docker rm -f "$name" >/dev/null 2>&1 || true
    rm -f "$out/$key.py"
}
trap cleanup EXIT
if [[ "$scenario" = checks ]]; then
    extra+=(-v "$a/kernel_check.py:/kernel_check.py:ro" -v "$a/regression.py:/regression.py:ro")
    test='python3 smoke.py; python3 /kernel_check.py; python3 /regression.py'
else
    test='bash /tests/test.sh; cat /logs/verifier/results.json; echo reward=$(cat /logs/verifier/reward.txt)'
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=2800m --memory-swap=2800m --name "$name" -v "$t/tests:/tests:ro" "${extra[@]}" "$image" bash -ec "$action; $test; echo peak_bytes=\$(cat /sys/fs/cgroup/memory.peak)" > "$out/$key.log"
tail -2 "$out/$key.log"
