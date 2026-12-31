#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
a=$PWD
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
name="sql-254-gradient-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory=3g --memory-swap=3g -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$a/r1/gradient.py:/gradient.py:ro" "bmebench-a-$id:r1" bash -ec '
bash /solution/solve.sh
g++ -shared -fPIC -O3 /tests/render_core.cpp -o /tmp/forward.so
PYTHONPATH=/workspace:/tests python3 /gradient.py /tmp/forward.so
'
