#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-121-biomechanics-a-biphasic-modeling-f
for name in "$@"; do
docker run --rm --network none --cpus 2 --memory 4096m -v "$PWD/$name":/control:ro -v "/data/shared/benchmarks/bme-bench/tasks/$id/tests":/suite:ro "bmebench-b-$id:verify" bash -ec '
cp -r /suite /tests
cp /control/fit.py .
cp /control/NewtonSolver.cpp src/NewtonSolver/
bash /tests/test.sh >&2
cat /logs/verifier/reward.txt >&2
cat /logs/verifier/results.json' > "$name/results.json"
head -6 "$name/results.json"
done
