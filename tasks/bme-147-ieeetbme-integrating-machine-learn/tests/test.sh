#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme147-verify-XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1

RESULTS_PATH="/logs/verifier/results.json"
REWARD_PATH="/logs/verifier/reward.txt"

python3 /tests/evaluate_hidden.py \
    --fixtures /tests/fixtures \
    --work-dir "${TMP_WORK}" \
    --workspace /workspace \
    --results "${RESULTS_PATH}" \
    --reward "${REWARD_PATH}"
STATUS=$?

if [[ ${STATUS} -ne 0 ]] || [[ ! -f "${REWARD_PATH}" ]]; then
    echo "0.0" > "${REWARD_PATH}"
    if [[ ! -f "${RESULTS_PATH}" ]]; then
        cat > "${RESULTS_PATH}" <<'EOF'
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_execution", "family": "verifier_crash", "passed": false, "errors": ["Verifier exited unexpectedly"]}]
}
EOF
    fi
fi

exit 0
