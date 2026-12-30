#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export VERIFIER_WORKSPACE="/workspace"

RESULTS_PATH="/logs/verifier/results.json"
REWARD_PATH="/logs/verifier/reward.txt"

python3 /tests/grader.py "$RESULTS_PATH" "$REWARD_PATH"
RC=$?

if [ "$RC" -ne 0 ] || [ ! -f "$REWARD_PATH" ] || [ ! -f "$RESULTS_PATH" ]; then
    cat > "$RESULTS_PATH" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"pass": false, "exit_code": $RC}},
  "cases": [{"id": "verifier_runtime", "family": "verifier_runtime", "pass": false, "detail": "grader exited with code $RC"}],
  "reward": 0.0
}
EOF
    printf "0.0\n" > "$REWARD_PATH"
fi

exit 0
