#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
exec docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -e PYTHONPATH=/workspace:/tests "bmebench-a-$id:dev" "$@"
