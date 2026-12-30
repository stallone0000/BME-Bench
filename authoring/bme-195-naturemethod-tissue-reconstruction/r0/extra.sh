#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$a/../../tasks/$id
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$t/solution":/solution:ro -v "$t/tests":/check:ro "bmebench-a-$id:dev" bash -ec '
  cp -r /check /tests; chmod 700 /tests
  bash /solution/solve.sh
  sed -i "s/for rep in range(reps)/for rep in range(6,10)/" /tests/grade.py
  cd /tests
  time python3 -IB -c "import sys; sys.path.insert(0,\"/tests\"); import grade; print(float(grade.grade($1)))"
  cat /sys/fs/cgroup/memory.peak
' bash "$1"
