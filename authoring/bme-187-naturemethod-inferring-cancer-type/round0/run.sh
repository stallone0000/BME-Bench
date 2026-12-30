#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A=$PWD
T=$(realpath "../../tasks/$(basename "$A")")
image=bmebench-a-$(basename "$A"):dev
mkdir -p results
if [[ $1 = build ]];then docker build -t "$image" "$T/environment";exit;fi
variant=$1
label=$2
seed=${3:-519}
tmp=$(mktemp -d)
mkdir "$tmp/log"
trap 'unlink "$tmp/verify.py"; unlink "$tmp/log/results.json"; unlink "$tmp/log/reward.txt"; rmdir "$tmp/log" "$tmp"' EXIT
sed "s/^SEED=519$/SEED=$seed/" "$T/tests/verify.py" > "$tmp/verify.py"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none \
 -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" -v "$A/a-controls:/controls:ro" \
 -v "$tmp/verify.py:/tests/verify.py:ro" -v "$tmp/log:/logs/verifier" "$image" \
 bash -ec 'if [[ "$1" = oracle ]]; then bash /solution/solve.sh; else bash "/controls/$1"; fi
 bash /tests/test.sh
 cat /logs/verifier/reward.txt
 cat /sys/fs/cgroup/memory.peak' _ "$variant" > "results/$label.log" 2>&1
cp "$tmp/log/results.json" "results/$label.json"
tail -c 225 "results/$label.log"
