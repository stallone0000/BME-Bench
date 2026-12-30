#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
git -C upstream-repo rev-parse HEAD
name=bme167-a-r2-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --memory-swap=4g --name "$name" \
    -v "$(realpath upstream-repo):/src:ro" -v "$PWD:/private:ro" \
    -v "$(realpath ../../tasks/$id/tests):/tests:ro" "bmebench-a-$id:r2" bash -ec '
    uname -m
    sha256sum Simulations/* TimeCalculation/SVB.py WeightOptimisation/Optimisation.py >/tmp/check
    python3 /private/extract.py
    sha256sum -c /tmp/check
    PYTHONPATH=.:/tests python3 /private/development/r2/state_audit.py'
