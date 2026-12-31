#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
repo=$(realpath "$a/upstream-repo")
name=sql-bme271-r2-linkage-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
git -c safe.directory="$repo" -C "$repo" rev-parse HEAD
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory 4g -v "$t/tests":/tests:ro -v "$t/solution":/solution:ro -v "$a/linkage.py":/linkage.py:ro -v "$a/r2/independent.py":/independent.py:ro -v "$repo/Spectrogram2fMRI.py":/encoder.py:ro -v "$repo/vmunet/vmamba.py":/spatial.py:ro "bmebench-a-$id:r2" bash -ec '
export PYTHONPATH=/workspace:/tests
python3 /linkage.py
python3 /independent.py
bash /solution/solve.sh
python3 smoke.py
'
