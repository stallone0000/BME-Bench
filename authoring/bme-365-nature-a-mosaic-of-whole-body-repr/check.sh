#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$a/../../tasks/$id"
image="bmebench-a-$id:dev"
if [ "$1" = build ]; then
    docker build --network=none -t "$image" "$t/environment"
    exit
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "sql-$id-$1-$2" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" "$image" bash -ec '
  if [ "$1" = oracle ]; then
    /solution/solve.sh
  else
    bash "/controls/$1.sh"
  fi
  for seed in "${@:2}"; do
    echo "suite $seed"
    time python3 -IB -c "import sys;sys.path.insert(0,\"/tests\");import check;print(\"reward\",float(check.run($seed)))" || echo "reward 0.0"
    cat /sys/fs/cgroup/memory.peak
  done' _ "$@"
