#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
RESULTS_JSON="${LOG_DIR}/results.json"
REWARD_TXT="${LOG_DIR}/reward.txt"
mkdir -p "${LOG_DIR}"

TMPDIR_VERIFIER="$(mktemp -d)"
cleanup() {
    rm -rf "${TMPDIR_VERIFIER}"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMPDIR_VERIFIER}"

set +e
timeout -k 10 540 python3 /tests/grade.py \
    --workspace /workspace \
    --results "${RESULTS_JSON}" \
    --reward "${REWARD_TXT}"
RC=$?
set -e

if [[ ! -s "${REWARD_TXT}" ]] || [[ ! -s "${RESULTS_JSON}" ]]; then
    cat > "${RESULTS_JSON}" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runner_abort": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"id": "runner_abort", "family": "runner_abort", "passed": false, "details": {"exit_code": ${RC}}}]
}
EOF
    printf "0.0\n" > "${REWARD_TXT}"
fi

exit 0
