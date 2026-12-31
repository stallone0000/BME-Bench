#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
id=$(basename "$(realpath ..)")
t=$(realpath "../../../tasks/$id")
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --network none --memory=3g --memory-swap=3g --name "sql-283-effect-$$" \
  -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/sensitivity.py:/sensitivity.py:ro" "bmebench-a-$id:dev" \
  bash -ec '/solution/solve.sh; python3 smoke.py >&2; python3 /sensitivity.py' > results/sensitivity.json
cat results/sensitivity.json
