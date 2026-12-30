#!/bin/bash
set -eu
idtask=bme-219-physicsinmed-modeling-bilateral-ly
a=$PWD/authoring/$idtask
t=$PWD/tasks/$idtask
label=$1
control=$2
seed=${3:-83}
name=sql-bme219-$label
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$a/a-controls:/controls:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -e CONTROL="$control" -e SEED="$seed" bmebench-a-$idtask:dev bash -ec '
if [[ "$CONTROL" == oracle ]]; then bash /solution/solve.sh; python3 smoke.py; else bash "/controls/$CONTROL.sh"; fi
if [[ "$SEED" == 83 ]]; then
  bash /tests/test.sh
  cat /logs/verifier/reward.txt
else
  if timeout -k 5s 570s python3 -I -B /tests/grade.py "$SEED"; then echo 1.0; else echo 0.0; fi
fi
cat /sys/fs/cgroup/memory.peak' >"$a/$label.log" 2>&1
tail -6 "$a/$label.log"
