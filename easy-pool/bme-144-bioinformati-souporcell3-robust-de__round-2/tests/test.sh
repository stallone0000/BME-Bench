#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_ROOT="$(mktemp -d /tmp/verify_run.XXXXXX)"
cleanup() {
    rm -rf "${TMP_ROOT}"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export VERIFIER_TMP_ROOT="${TMP_ROOT}"

python3 -B /tests/verifier.py
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"fatal":{"total":1,"pass":0,"fail":1}},"cases":[{"name":"verifier_fatal","family":"fatal","passed":false,"detail":"verifier exited with code %d without writing results.json"}]}\n' "${rc}" > /logs/verifier/results.json
fi

exit 0
