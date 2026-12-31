#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --name sql-270-probe-$$ --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network=none \
  -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/regression.py:/regression.py:ro" "bmebench-a-$id:dev" bash -ec '
python3 smoke.py
/solution/solve.sh
/solution/solve.sh
python3 smoke.py
python3 /regression.py' | tee "$a/repair/regression.log"
