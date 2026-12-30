#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$a/../../tasks/$id
case "$1" in
oracle) src="$t/solution";;
*) src="$a/a-controls/$1";;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g   -v "$src":/ref:ro -v "$t/tests":/check:ro "bmebench-a-$id:dev" bash -ec '
  cp -r /check /tests; chmod 700 /tests; mkdir /solution; chmod 700 /solution; cp -r /ref/. /solution/
  bash /solution/solve.sh
  if test "$1" = official; then
    time bash /tests/test.sh; cat /logs/verifier/reward.txt
  else
    cd /tests
    time python3 -IB -c "import sys; sys.path.insert(0,\"/tests\"); import grade; print(float(grade.grade($1, $2)))"
  fi
  cat /sys/fs/cgroup/memory.peak
' bash "${2:-official}" "${3:-10}"
