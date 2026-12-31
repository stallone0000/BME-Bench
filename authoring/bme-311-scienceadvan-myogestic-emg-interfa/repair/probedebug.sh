#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")"/.. && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none \
 -v "$t/tests:/tests:ro" -v "$a/fresh:/legacy:ro" -v "$a/repair:/probe:ro" -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec 'bash /solution/solve.sh; cat /probe/debug.py >> outputs/filters.py; python3 /probe/diag.py "$@"' test "$@"
