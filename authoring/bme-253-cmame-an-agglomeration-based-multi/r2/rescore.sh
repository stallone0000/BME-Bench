#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
name=sql-bme253-rescore-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --name "$name" -v "$t:/task:ro" -v "$a:/private:ro" "bmebench-a-$id:r2" bash -ec '
cd /private/r2
python3 -B verify_evidence.py --check "$@"' bash "$@"
