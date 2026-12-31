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
mkdir -p "$a/repair"
docker run --name "sql-257-$log-$$" --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$t/tests:/tests:ro" -v "$a/repair/b-original/hidden_phantoms.py:/tests/hidden_phantoms.py:ro" -v "$a/repair/b-original/verifier.py:/tests/verifier.py:ro" -v "$src:/solution:ro" "$tag" bash -ec '
/solution/solve.sh
if [ -n "$1" ]; then
    mkdir /stress
    cp /tests/* /stress/
    sed -i "s/base_seed: int = 20260700/base_seed: int = $1/" /stress/hidden_phantoms.py
    grep -q "base_seed: int = $1" /stress/hidden_phantoms.py
    /stress/test.sh >&2
else
    /tests/test.sh >&2
fi
cat /logs/verifier/results.json
echo peak "$(cat /sys/fs/cgroup/memory.peak)" >&2
' run "$seed" >"$a/repair/$log.json" 2> >(tee "$a/repair/$log.log" >&2)
