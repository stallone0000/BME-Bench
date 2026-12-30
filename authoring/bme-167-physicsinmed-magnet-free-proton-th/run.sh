#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
opts=()
if [[ ${ARCHIVE:-0} == 1 ]]; then
    t=$(realpath "../../easy-pool/${id}__round-1")
    opts+=(-v "$t/environment:/archive:ro")
fi
name="bme167-a-r2-$$"
cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
   --name "$name" --network none --memory=4g --memory-swap=4g \
   -v "$PWD:/private:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "${opts[@]}" \
   bmebench-a-$id:r2 bash -ec "$*"
