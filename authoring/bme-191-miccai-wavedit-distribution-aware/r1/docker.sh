#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r1
name="bme191-r1-a-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
override=()
if [[ ${SUITE:-dev} = fresh ]]; then
    override+=(-v "$a/r1/fresh.py:/tests/verify_suite.py:ro")
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --memory=3g --network none --name "$name" -v "$a/a-controls:/controls:ro" -v "$a/r1:/audit:ro" \
  -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" "${override[@]}" "$tag" bash -ec "$1" -- "${@:2}"
