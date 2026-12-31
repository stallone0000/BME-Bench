#!/bin/bash
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$A")
T=$(realpath "$A/../../tasks/$id")
img=bmebench-a-$id:r1
src=$T/solution
entry=solve.sh
if [ "$1" != oracle ]; then src=$A/a-controls/$1; entry=install.sh; fi
dest=$A/runs-r1/$2
mkdir -p "$dest"
suite=$T/tests
args=()
if [ "${3:-}" = old ]; then
    suite=$A/round0/tests
elif [ "${3:-}" != "" ]; then
    sed "s/^SEED = .*/SEED = $3/" "$suite/run_verifier.py" > "$dest/run_verifier.py"
    args+=(-v "$dest/run_verifier.py:/tests/run_verifier.py:ro")
fi
name="sql-291-r1-$2-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network=none --memory=3g --memory-swap=3g --name "$name" \
 -v "$suite:/tests:ro" -v "$src:/solution:ro" -v "$dest:/logs/verifier" "${args[@]}" "$img" \
 bash -ec "bash /solution/$entry; start=\$(date +%s%N); bash /tests/test.sh; echo \$((\$(date +%s%N)-start)) >/logs/verifier/ns; cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak; cat /logs/verifier/reward.txt" 2>&1 | tee "$dest/output.log"
