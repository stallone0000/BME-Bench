#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"
rm -f "${LOG_DIR}/results.json" "${LOG_DIR}/reward.txt"

TMP_DIR="$(mktemp -d /tmp/verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
timeout -k 10 580 python3 "${TEST_DIR}/run_verifier.py"
RC=$?
set -e

if [[ ! -f "${LOG_DIR}/results.json" || ! -f "${LOG_DIR}/reward.txt" ]]; then
    REASON="verifier crashed with exit code ${RC}"
    if [[ ${RC} -eq 124 || ${RC} -eq 137 ]]; then
        REASON="verifier timed out after 580s guard (exit code ${RC})"
    fi
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime_guard": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runtime_guard", "name": "execution_completed", "passed": false, "details": {"reason": "${REASON}", "exit_code": ${RC}}}]
}
EOF
    printf "0.0\n" > "${LOG_DIR}/reward.txt"
fi

exit 0
