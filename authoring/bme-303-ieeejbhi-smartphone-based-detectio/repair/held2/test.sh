#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme303_verifier_XXXXXX)"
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

python3 /tests/verify_bme303.py
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"harness": {"total": 1, "pass": 0, "fail": 1, "passed": false}}, "cases": [{"id": "verifier_exit", "family": "harness", "passed": false, "detail": "verify_bme303.py exited with code $RC without results.json"}]}
EOF
fi

exit 0
