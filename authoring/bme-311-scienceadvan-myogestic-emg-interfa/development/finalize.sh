#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:dev
(cd "$t"; python3 "$a/limits.py")
cp "$t"/tests/grade.py fresh/grade.py
cp "$t/tests/"* fresh/
sed -i 's/^SEED = .*/SEED = 1003361550/' fresh/grade.py
python3 check.py
docker build -t "$tag" "$t/environment"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --network none -v "$t/tests:/tests:ro" -v "$a/audit.py:/audit.py:ro" "$tag" bash -ec 'python3 smoke.py && python3 -I -B /audit.py'
