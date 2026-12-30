#!/bin/bash
set -eu
cd "$(dirname "$0")"
T="$(realpath ../../tasks/${PWD##*/})"
control=${1:-oracle}
case $control in
 oracle) script=$T/solution/solve.sh;;
 *) script=$PWD/a-controls/$control.sh;;
esac
tests=${2:-$T/tests}
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$tests:/tests:ro" -v "$script:/run.sh:ro" "bmebench-a-${PWD##*/}:dev" bash -ec '
bash /run.sh
time bash /tests/test.sh
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak'
