#!/usr/bin/env bash
set -u -o pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/verify_bme216.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export VERIFY_WORKSPACE="/workspace"
export VERIFY_RESULTS_PATH="/logs/verifier/results.json"
export VERIFY_REWARD_PATH="/logs/verifier/reward.txt"

# Run isolated verifier subprocess with hard 540s wall timeout inside 600s Harbor budget
set +e
timeout --signal=TERM --kill-after=15 540 python3 -u /tests/verify_bme216.py
RC=$?
set -e

if [[ $RC -ne 0 || ! -f "$VERIFY_RESULTS_PATH" || ! -f "$VERIFY_REWARD_PATH" ]]; then
    cat > "$VERIFY_RESULTS_PATH" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F00_runner": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "F00_runner", "name": "verifier_exit", "passed": false, "detail": {"exit_code": $RC}}]
}
EOF
    echo "0.0" > "$VERIFY_REWARD_PATH"
fi

exit 0
