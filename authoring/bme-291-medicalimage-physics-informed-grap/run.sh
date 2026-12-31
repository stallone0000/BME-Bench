#!/bin/bash
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$A")
T=$(realpath "$A/../../tasks/$id")
img=bmebench-a-$id:dev
src=$T/solution
entry=solve.sh
if [ "$1" != oracle ]; then src=$A/a-controls/$1; entry=install.sh; fi
dest=$A/runs/$2
mkdir -p "$dest"
args=()
if [ "${3:-}" != "" ]; then
    sed "s/^SEED = .*/SEED = $3/" "$T/tests/verify.py" > "$dest/verify.py"
    args+=(-v "$dest/verify.py:/tests/verify.py:ro")
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network=none --memory=3g --memory-swap=3g --name "sql-291-$2" \
 -v "$T/tests:/tests:ro" -v "$src:/solution:ro" -v "$dest:/logs/verifier" "${args[@]}" "$img" \
 bash -ec "bash /solution/$entry && bash /tests/test.sh; cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak; cat /logs/verifier/reward.txt" 2>&1 | tee "$dest/output.log"
