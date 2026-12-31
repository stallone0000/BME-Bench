#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
id=bme-251-miccai-mind-the-detail-uncovering
a=$PWD/authoring/$id
t=$PWD/tasks/$id
tag=bmebench-a-$id:r1
name=sql-bme251-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none -m 4096m "${@:2}" "$tag" bash -ec "$1"
