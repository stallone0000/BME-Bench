#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
img=bmebench-a-$id:dev
docker run --name sql-257-check-$$ --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a:/private:ro" -v "$(realpath "$a/upstream-repo"):/pinned:ro" "$img" bash -ec '
python3 smoke.py
/solution/solve.sh
python3 smoke.py --run
python3 /private/crosscheck.py
' | tee "$a/repair/crosscheck.log"
