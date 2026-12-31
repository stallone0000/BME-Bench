#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
tag=bmebench-a-$id:dev
kind=$1
log=$2
seed=${3:-}
if [ "$kind" = oracle ]; then src=$t/solution; else src=$a/a-controls/$kind; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$t/tests:/tests:ro" -v "$src:/solution:ro" "$tag" bash -ec '
/solution/solve.sh
if [ -z "$1" ]; then
    /tests/test.sh
    echo reward "$(cat /logs/verifier/reward.txt)"
else
    python3 -I -c "import sys; sys.path.insert(0,\"/tests\"); import check; print(\"reward\",float(check.evaluate(int(sys.argv[1]))))" "$1"
fi
echo peak "$(cat /sys/fs/cgroup/memory.peak)"
' run "$seed" 2>&1 | tee "$a/$log.log"
