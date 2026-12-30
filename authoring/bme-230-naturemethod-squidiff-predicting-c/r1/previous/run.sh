#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$PWD
id=${PWD##*/}
t=$a/../../tasks/$id
img=bmebench-a-$id:dev
mode=$1
tests=$t/tests
if [ "${2:-}" = fresh ]; then tests=$a/fresh; fi
if [ "${2:-}" = stress ]; then tests=$a/stress; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --memory-swap 3g -e PYTHONDONTWRITEBYTECODE=1 -v "$a:/private:ro" -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -e MODE="$mode" "$img" bash -ec '
case "$MODE" in
oracle) bash /solution/solve.sh; python3 smoke.py ;;
nop|standalone_bypass) bash /private/a-controls/$MODE ;;
*) BODY=a-controls/$MODE python3 /private/patch.py ;;
esac
time bash /tests/test.sh
echo reward $(cat /logs/verifier/reward.txt)
cat /sys/fs/cgroup/memory.peak'
