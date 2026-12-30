#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-223-naturecommun-cell-cycle-dependent
tag=bmebench-a-$id:dev
t=$(realpath "../../tasks/$id")
mode=$1
label=${2:-$1}
dir="$PWD/repair/$label"
mkdir -p "$dir"
extra=()
tests="$t/tests"
if [[ $label == original* ]]; then tests="$PWD/r2-before-repair/tests"; fi
if [[ $label == fresh* || $label == pilot* ]]; then
    sed "s/0x7A91C3E5/$(cat "repair/${label%[0-9]}.seed")/g" "$tests/grader.cpp" >"$dir/validation.cpp"
    extra+=(-v "$dir/validation.cpp:/tests/grader.cpp:ro")
fi
case "$mode" in
oracle) prep=/solution/solve.sh; extra+=(-v "$t/solution:/solution:ro");;
reference) prep='cp /reference.cpp /workspace/genome.cpp'; extra+=(-v "$PWD/b-controls/r2/ref_exact_genome.cpp:/reference.cpp:ro");;
*) prep=/controls/$mode/run.sh; extra+=(-v "$PWD/a-controls:/controls:ro");;
esac
name=sql-223-repair-$label-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "$name" -v "$tests:/tests:ro" -v "$dir:/logs/verifier" "${extra[@]}" "$tag" bash -ec "$prep; time /tests/test.sh; cat /sys/fs/cgroup/memory.peak; cat /logs/verifier/reward.txt" 2>&1 | tee "$dir/run.log"
