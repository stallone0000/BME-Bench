#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

cleanup() {
    rm -rf /tmp/bme_src_* /tmp/bme_tgt_* 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify_bme181.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"runtime","name":"verifier_exit","passed":false,"detail":"exit code %d"}]}\n' "$rc" > /logs/verifier/results.json
fi
exit 0
