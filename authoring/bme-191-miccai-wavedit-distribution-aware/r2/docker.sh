#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r2
name="bme191-r2-a-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
override=()
if [[ ${SUITE:-dev} = fresh ]]; then
    override+=(-v "$a/r2/fresh.py:/tests/grader_main.py:ro")
elif [[ ${SUITE:-dev} = prior ]]; then
    prior=$(dirname "$(dirname "$a")")/easy-pool/${id}__round-1
    t="$prior"
    override+=(-v "$prior/environment:/prior:ro")
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --memory=3g --network none --name "$name" -v "$a/a-controls:/controls:ro" -v "$a/r2:/audit:ro" \
  -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" "${override[@]}" "$tag" bash -ec "$1" -- "${@:2}"
