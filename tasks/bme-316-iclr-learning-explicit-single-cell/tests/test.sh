#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

WORK_TMP="$(mktemp -d /tmp/verify_XXXXXX)"
cleanup() {
    rm -rf "$WORK_TMP"
}
trap cleanup EXIT

python3 /tests/verifier.py \
    --workspace /workspace \
    --log-dir /logs/verifier \
    --tmp-dir "$WORK_TMP"
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"F00_crash": {"total": 1, "pass": 0, "fail": 1, "passed": false}}, "cases": [{"family": "F00_crash", "name": "verifier_crash", "passed": false, "detail": "verifier exited with code ${RC}"}]}
EOF
fi

exit 0
