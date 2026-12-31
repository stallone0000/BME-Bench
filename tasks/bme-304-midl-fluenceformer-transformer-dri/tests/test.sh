#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export TMPDIR="${TMP_DIR}"

if ! python3 /tests/run_verifier.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf "0.0\n" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"verifier_exit","family":"runtime","passed":false,"detail":"non-zero verifier exit"}]}\n' > /logs/verifier/results.json
    fi
fi

exit 0
