#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
img=bmebench-a-$id:dev
docker run --name "sql-257-pair-$$" --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "$img" bash -ec '
/solution/solve.sh
mkdir /double
cp /tests/* /double/
sed -i "s/n_preps = 6/n_preps = 12/" /double/verifier.py
/double/test.sh >&2
cat /logs/verifier/results.json
echo peak "$(cat /sys/fs/cgroup/memory.peak)" >&2
' >"$a/repair/pair-pilot.json" 2> >(tee "$a/repair/pair-pilot.log" >&2)
