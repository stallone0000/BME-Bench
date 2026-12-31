#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
RESULTS_JSON="${LOG_DIR}/results.json"
REWARD_TXT="${LOG_DIR}/reward.txt"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_JSON="${TMP_DIR}/results.json"
TMP_REWARD="${TMP_DIR}/reward.txt"

timeout --signal=TERM --kill-after=10 570 \
    python3 /tests/verify_bme219.py "${TMP_JSON}" "${TMP_REWARD}" \
    > "${TMP_DIR}/verifier.stdout" 2> "${TMP_DIR}/verifier.stderr"
RC=$?

if [ -s "${TMP_JSON}" ] && [ -s "${TMP_REWARD}" ]; then
    cp "${TMP_JSON}" "${RESULTS_JSON}"
    cp "${TMP_REWARD}" "${REWARD_TXT}"
else
    REASON="verifier exited with code ${RC}"
    if [ "${RC}" -eq 124 ] || [ "${RC}" -eq 137 ]; then
        REASON="verifier timed out after 570s (code ${RC})"
    fi
    STDERR_SNIP=""
    if [ -s "${TMP_DIR}/verifier.stderr" ]; then
        STDERR_SNIP="$(tail -c 800 "${TMP_DIR}/verifier.stderr" | tr '\n' ' ' | sed 's/"/\\"/g')"
    fi
    cat > "${RESULTS_JSON}" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_execution": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_execution", "id": "runner", "status": "fail", "detail": "${REASON}: ${STDERR_SNIP}"}]
}
EOF
    printf "0.0\n" > "${REWARD_TXT}"
fi

exit 0
