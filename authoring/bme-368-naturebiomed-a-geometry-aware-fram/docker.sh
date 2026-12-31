#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(cd "$a/../../tasks/$id" && pwd)
tag=bmebench-a-$id:dev
if [[ $1 == build ]]; then
    docker build --network none -t "$tag" "$t/environment"
    exit
fi
name=sql-368-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --name "$name" --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "$tag" "$@"
