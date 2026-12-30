#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
git -C upstream-repo rev-parse HEAD
docker run --rm --network none --memory=4g --memory-swap=4g --cpus=2 \
    -v "$(realpath upstream-repo):/src:ro" -v "$PWD:/private:ro" \
    -v "$(realpath ../../tasks/$id/tests):/tests:ro" "bmebench-a-$id:r1" bash -ec '
    uname -m
    sha256sum Simulations/* TimeCalculation/SVB.py WeightOptimisation/Optimisation.py >/tmp/check
    python3 /private/extract.py
    sha256sum -c /tmp/check
    PYTHONPATH=/tests python3 /private/development/r1/state_audit.py'
