#!/bin/bash
set -eu
dir=$(mktemp -d /tmp/replay.XXXXXXXX)
trap 'rm -rf "$dir"' EXIT
out=/logs/verifier
mkdir -p "$out" "$dir/models"
echo 0.0 > "$out/reward.txt"
echo '{"reward":0.0,"error":"staging failure or timeout"}' > "$out/results.json"
for f in __init__ engine sampling model self_attention; do
    cp "/workspace/models/$f.py" "$dir/models/"
done
cp /tests/worker.py "$dir/"
chmod 755 "$dir" "$dir/models"
chmod 644 "$dir/worker.py" "$dir"/models/*.py
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
timeout -k 5 570 python3 -IB /tests/verify_suite.py "$dir" "$out" || true
