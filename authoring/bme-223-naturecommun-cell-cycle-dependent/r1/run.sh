#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-223-naturecommun-cell-cycle-dependent
tag=bmebench-a-$id:r1
t=$(realpath "../../tasks/$id")
mode=$1
label=${2:-$1}
dir="$PWD/runs/$label"
mkdir -p "$dir"
extra=()
if [[ $label == fresh* ]]; then
    sed "s/0x497bae27360aad38ULL/$(cat validation.seed)/" "$t/tests/verify_engine.cpp" >"$dir/validation.cpp"
    extra+=(-v "$dir/validation.cpp:/tests/verify_engine.cpp:ro")
fi
if [[ $mode == oracle ]]; then
    prep=/solution/solve.sh
    extra+=(-v "$t/solution:/solution:ro")
else
    prep=/controls/$mode/run.sh
    extra+=(-v "$PWD/a-controls:/controls:ro")
fi
name=sql-223-a-r1-$label-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --memory-swap=4g --name "$name" -v "$t/tests:/tests:ro" -v "$dir:/logs/verifier" "${extra[@]}" "$tag" bash -ec "$prep; time /tests/test.sh; cat /sys/fs/cgroup/memory.peak; cat /logs/verifier/reward.txt" 2>&1 | tee "$dir/run.log"
