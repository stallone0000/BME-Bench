#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace
export OMP_NUM_THREADS=2
export OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""

WORK_ROOT="$(mktemp -d /tmp/bme157_verify_XXXXXX)"
cleanup() {
    rm -rf "$WORK_ROOT"
}
trap cleanup EXIT

RESULTS_JSON="/logs/verifier/results.json"
REWARD_TXT="/logs/verifier/reward.txt"

python3 /tests/verify_suite.py \
    --work-root "$WORK_ROOT" \
    --results-json "$RESULTS_JSON" \
    --reward-txt "$REWARD_TXT"
RC=$?

if [ ! -f "$REWARD_TXT" ]; then
    echo "0.0" > "$REWARD_TXT"
fi
if [ ! -f "$RESULTS_JSON" ]; then
    cat <<EOF > "$RESULTS_JSON"
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"id": "verifier_crash", "family": "verifier_crash", "passed": false, "detail": "Verifier exited with code ${RC} before writing results.json"}]}
EOF
fi

exit 0
