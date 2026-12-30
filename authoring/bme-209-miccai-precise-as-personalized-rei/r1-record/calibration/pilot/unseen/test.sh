#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

python3 /tests/verify.py || true

if [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{},"cases":[{"id":"missing_results","family":"verifier_runtime","passed":false,"details":{}}]}\n' > /logs/verifier/results.json
fi
exit 0
