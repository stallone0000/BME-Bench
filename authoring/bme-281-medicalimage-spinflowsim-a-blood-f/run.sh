#!/bin/bash
set -eu
id=bme-281-medicalimage-spinflowsim-a-blood-f
A=$(realpath "$(dirname "$0")")
T=$(realpath "$A/../../tasks/$id")
tag=bmebench-a-$id:dev
mode=${1:-oracle}
suite=${2:-dev}
extra=()
case $mode in
oracle) extra+=(-v "$T/solution:/solution:ro"); command='bash /solution/solve.sh' ;;
*) extra+=(-v "$A/a-controls:/controls:ro"); command="bash /controls/$mode.sh" ;;
esac
if [ "$suite" = stress ]; then
    extra+=(-v "$A/stress.py:/tests/grade.py:ro")
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network=none -v "$T/tests:/tests:ro" "${extra[@]}" "$tag" bash -c "set -e; $command; python3 smoke.py; bash /tests/test.sh || :; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak"
