#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
RESULTS_JSON="${LOG_DIR}/results.json"
REWARD_TXT="${LOG_DIR}/reward.txt"
WORKSPACE_DIR="/workspace"
TESTS_DIR="/tests"

mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

# Stage ONLY the three fixed harness files and the two editable submission files
mkdir -p "${TMP_DIR}/models"
for f in __init__.py engine.py sampling.py self_attention.py model.py; do
    if [ -f "${WORKSPACE_DIR}/models/${f}" ]; then
        cp "${WORKSPACE_DIR}/models/${f}" "${TMP_DIR}/models/${f}"
    fi
done

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export TORCH_NUM_THREADS=2

# Run in Python isolated mode (-I) with hard 575s timeout inside 600s verifier
timeout --signal=TERM --kill-after=10 575 \
    python3 -I "${TESTS_DIR}/verify_suite.py" \
    "${WORKSPACE_DIR}" "${TMP_DIR}" "${RESULTS_JSON}" "${REWARD_TXT}"
RC=$?

if [ ! -f "${RESULTS_JSON}" ] || [ ! -f "${REWARD_TXT}" ]; then
    REASON="verifier_crashed_rc_${RC}"
    if [ "${RC}" -eq 124 ] || [ "${RC}" -eq 137 ]; then
        REASON="verifier_timeout_exceeded"
    fi
    cat > "${RESULTS_JSON}" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F00_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_execution", "family": "F00_runtime", "pass": false, "details": {"reason": "${REASON}", "exit_code": ${RC}}}]
}
EOF
    echo "0.0" > "${REWARD_TXT}"
fi

exit 0
