#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
id=${PWD##*/}
name="sql-255-profile-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --network none --memory=4g -v "$(realpath "../../tasks/$id/tests"):/tests:ro" \
    -v "$PWD/development-r2/profile_oracle.py:/check.py:ro" -v "$(realpath "../../tasks/$id/solution"):/solution:ro" -e PYTHONPATH=/workspace:/tests "bmebench-a-$id:r2" bash -ec 'bash /solution/solve.sh; python3 /check.py'
