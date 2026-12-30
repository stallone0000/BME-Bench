#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=${PWD##*/}
name=sql-220-scalar-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
timeout -k 5 60 docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none -v "$PWD/r1scalar.py:/scalar.py:ro" -v "$(realpath ../../tasks/$t/tests):/tests:ro" -v "$(realpath ../../tasks/$t/solution):/solution:ro" bmebench-a-$t:r1 bash -ec 'python3 /scalar.py; bash /solution/solve.sh; python3 smoke.py'
