#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme_verify_XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export BME_WORKSPACE="/workspace"
export VERIFIER_LOG_DIR="/logs/verifier"

python3 /tests/evaluator.py
rc=$?

if [[ $rc -ne 0 || ! -f /logs/verifier/reward.txt || ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"passed":false,"total":1,"pass":0}},"cases":[{"name":"verifier_exit","family":"runtime","passed":false,"detail":"exit_code=%d"}]}\n' "$rc" > /logs/verifier/results.json
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
