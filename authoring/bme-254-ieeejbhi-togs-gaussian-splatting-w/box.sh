#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
img=bmebench-a-$id:r2
run=$1
suite=$2
where=$a/a-controls/$run
if [[ $run = oracle ]]; then where=$t/solution; fi
name="sql-254-r2-$run-$suite-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory=4g --memory-swap=4g -v "$where:/control:ro" -v "$t/tests:/original:ro" -e SUITE="$suite" "$img" bash -ec '
cp -r /original /tests
if [[ "$SUITE" != dev ]]; then sed -i "s/^SEED_BASE = .*/SEED_BASE = $SUITE/" /tests/run_verifier.py; fi
if test -e /control/solve.sh; then bash /control/solve.sh; python3 smoke.py >&2; else bash /control/run.sh; fi
time bash /tests/test.sh >/tmp/test.out
echo reward $(cat /logs/verifier/reward.txt) peak $(cat /sys/fs/cgroup/memory.peak 2>/dev/null || true) >&2
cat /logs/verifier/results.json
'
