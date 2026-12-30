#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMPDIR_VERIFIER="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIFIER"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verifier.py "$TMPDIR_VERIFIER"
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"grader_crash","name":"verifier_exit","status":"fail","detail":"verifier exited rc=%d"}]}\n' "$rc" > /logs/verifier/results.json
fi
exit 0
