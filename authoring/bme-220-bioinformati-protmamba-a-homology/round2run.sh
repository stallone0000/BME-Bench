#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
t=${PWD##*/}
T="$(realpath ../../tasks/$t)"
c=${1:-oracle}
out=$PWD/round2/$2
mkdir -p "$out"
src=$PWD/a-controls/$c
if [[ $c = oracle ]]; then src=$T/solution; fi
image=bmebench-a-$t:r2
name="sql-220-r2-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
timeout -k 10 640 docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory=4g --memory-swap=4g -v "${3:-$T/tests}:/tests:ro" -v "$src:/solution:ro" -v "$out:/logs/verifier" "$image" bash -ec '
rm -f /logs/verifier/reward.txt /logs/verifier/results.json
bash /solution/solve.sh
if [[ -e /solution/kernel.cpp ]]; then python3 smoke.py; fi
bash /tests/test.sh
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak' 2>&1 | tee "$out/log"
