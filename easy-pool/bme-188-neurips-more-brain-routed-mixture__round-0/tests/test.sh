#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme188-verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_DIR}"

python3 -u /tests/run_verifier.py || true

if [[ ! -f /logs/verifier/reward.txt ]]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"id":"missing_results","family":"F0","passed":false,"detail":"Verifier did not emit results.json"}]}\n' > /logs/verifier/results.json
fi
exit 0
