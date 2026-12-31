#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /workspace
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
sha256sum --check --quiet /tests/frozen.sha256 || exit 0
sed '/^    def encode(/,$d' model/PSG_Encoder.py | sha256sum --check --quiet /tests/layout.sha256 || exit 0
if python3 -I /tests/grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi
