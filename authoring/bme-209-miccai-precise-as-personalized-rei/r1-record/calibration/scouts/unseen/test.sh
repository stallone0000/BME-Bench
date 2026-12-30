#!/usr/bin/env bash
set -eu
mkdir -p /logs/verifier
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
printf '0.0\n' > /logs/verifier/reward.txt
printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{},"cases":[{"id":"missing_results","family":"verifier_runtime","passed":false,"details":{}}]}\n' > /logs/verifier/results.json
python3 /tests/verify.py || printf '0.0\n' > /logs/verifier/reward.txt
