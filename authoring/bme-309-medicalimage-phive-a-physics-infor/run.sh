#!/bin/bash
set -eu
id=bme-309-medicalimage-phive-a-physics-infor
a=$PWD/authoring/$id
t=$PWD/tasks/$id
mode=$1
suite=${2:-tests}
if [[ "$mode" == oracle ]]; then
  src=$t/solution
  script=solve.sh
else
  src=$a/a-controls/$mode
  script=apply.sh
fi
tests=$t/tests
if [[ "$suite" != tests ]]; then tests=$a/$suite; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name sql-309-$mode-$$ -v "$tests:/tests:ro" -v "$src:/install:ro" bmebench-a-$id:dev bash -ec "bash /install/$script; bash /tests/test.sh; echo reward \$(cat /logs/verifier/reward.txt); echo peak \$(cat /sys/fs/cgroup/memory.peak)"
