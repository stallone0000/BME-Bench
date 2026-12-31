#!/bin/bash
set -euo pipefail
a="$(dirname "$(realpath "$0")")"
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
case "$1" in
  reference) prepare=/solution/solve.sh;;
  *) prepare="/controls/$1";;
esac
tests="$t/tests"
if [ "${2:-dev}" = fresh ]; then
  tests="$a/fresh"
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --memory-swap 3g -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "bmebench-a-$id:dev" bash -ec "$prepare; /tests/test.sh"
