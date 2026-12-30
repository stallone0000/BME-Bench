#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
t=$(realpath "../../tasks/$id")
control=$1
testdir=${2:-$t/tests}
if [ "$control" = oracle ]; then
  script="$t/solution/solve.sh"
else
  script="$PWD/a-controls/$control.sh"
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "sql-a229-$$" -v "$script:/install.sh:ro" -v "$testdir:/tests:ro" bmebench-a-$id:dev bash -ec '
bash /install.sh
time bash /tests/test.sh
echo reward $(cat /logs/verifier/reward.txt)
echo peak $(cat /sys/fs/cgroup/memory.peak)
'
