#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/results.json

TMP_WORK="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_WORK"

timeout -k 3 600 python3 /tests/run_verifier.py
rc=$?

if [[ $rc -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    printf '0.0\n' > /logs/verifier/reward.txt
    if [[ ! -f /logs/verifier/results.json ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"runtime","name":"verifier_exit","passed":false,"detail":"verifier exited with code %d"}],"reward":0.0}\n' "$rc" > /logs/verifier/results.json
    fi
fi

exit 0
