#!/bin/bash
set -eu
idtask=bme-219-physicsinmed-modeling-bilateral-ly
a=$PWD/authoring/$idtask
t=$PWD/tasks/$idtask
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name sql-bme219-pilot -v "$a:/out" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -e PYTHONPATH=/tests:/workspace -e REP="${1:-4}" -e SEED="${2:-83}" -e NAME="${3:-dev}" bmebench-a-$idtask:dev bash -ec '
bash /solution/solve.sh
if [[ "$NAME" == strong* ]]; then cat /out/a-controls/strong_competent_baseline.py >> planning.py; fi
python3 /out/dev.py'
