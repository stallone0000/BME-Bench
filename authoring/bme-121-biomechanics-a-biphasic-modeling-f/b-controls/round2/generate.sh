#!/bin/bash
# Regenerate hidden fixtures with the independent reference solver.
# usage: generate.sh SEED SHIFT OUTDIR   (writes OUTDIR/cases.json, OUTDIR/latent.json, OUTDIR/gen.log)
set -eu
cd "$(dirname "$0")"
id=bme-121-biomechanics-a-biphasic-modeling-f
root=/data/shared/benchmarks/bme-bench
mkdir -p "$3"
out=$(realpath "$3")
docker run --rm --network none --memory 3g --cpus 2 -e SEED="$1" -e SHIFT="$2" -e OUT=/out/cases.json \
  -v "$root/authoring/$id/b-controls/solver.cpp:/reference.cpp:ro" -v "$root/tasks/$id/tests:/suite:ro" -v "$out:/out" \
  "bmebench-b-$id:verify" bash -ec '
cp /reference.cpp src/NewtonSolver/NewtonSolver.cpp
./build.sh
cp -r /suite /tests
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python3 /tests/make.py /out/latent.json
chmod 666 /out/*' 2>&1 | tee "$out/gen.log"
