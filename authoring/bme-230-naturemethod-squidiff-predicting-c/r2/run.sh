#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
a=$PWD
id0=${PWD##*/}
t=$(realpath "../../tasks/$id0")
img=bmebench-a-$id0:r2
mode=$1
tests=$t/tests
if [[ ${2:-dev} == fresh ]]; then tests=$a/r2/fresh; fi
name=sql-panel-r2-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
script=$a/r2/bench.py
if [[ "$mode" = brute ]]; then script=$a/r2/brute.py; fi
control=$a/a-controls/$mode
if [[ "$mode" = oracle || "$mode" = brute || "$mode" = bench ]]; then control=$t/solution; fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory 4g --memory-swap 4g -v "$tests:/tests:ro" -v "$control:/control:ro" -v "$script:/bench.py:ro" -e MODE="$mode" "$img" bash -ec '
case "$MODE" in
oracle|brute|bench) bash /control/solve.sh; if [ "$MODE" = oracle ]; then python3 smoke.py; fi ;;
*) bash /control/run.sh ;;
esac
if [ "$MODE" = bench ] || [ "$MODE" = brute ]; then python3 /bench.py; exit; fi
SECONDS=0
bash /tests/test.sh
echo "wall $SECONDS peak $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo 0) reward $(cat /logs/verifier/reward.txt)"
cat /logs/verifier/results.json'
