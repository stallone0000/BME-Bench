#!/bin/bash
set -euo pipefail
a="$(cd "$(dirname "$0")/.." && pwd)"
id="${a##*/}"
t="$(dirname "$(dirname "$a")")/tasks/$id"
name="sql-321-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "$name" \
 -v "${SRC:-$t/solution}:/solution:ro" -v "$t/tests:/testsrc:ro" -v "$a/repair:/private:ro" \
 "bmebench-a-$id:dev" bash -ec 'cp -r /testsrc /tests; bash /solution/solve.sh; "$@"' -- "$@"
