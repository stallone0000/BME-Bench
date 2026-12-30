#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_CLEANUP_DIR="$(mktemp -d /tmp/bme230_grader.XXXXXX)"
cleanup() {
    rm -rf "$TMP_CLEANUP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify.py
RC=$?

if [[ $RC -ne 0 || ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
    if [[ ! -f /logs/verifier/results.json ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"grader":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"verifier_crash","family":"grader","passed":false,"detail":"verify.py exited with code %d"}]}\n' "$RC" > /logs/verifier/results.json
    fi
fi

exit 0
