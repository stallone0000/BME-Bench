#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
cd /tests
chmod 700 /tests 2>/dev/null || true
if python3 -IB verify.py; then
    echo 1.0 >/logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak 2>/dev/null || true
