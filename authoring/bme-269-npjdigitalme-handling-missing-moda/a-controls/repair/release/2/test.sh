#!/usr/bin/env bash
set -u

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT
export TMPDIR="$TMP_DIR"

set +e
timeout -k 10 560 python3 /tests/verify.py
RC=$?
set -e

if [[ ! -f "${LOG_DIR}/reward.txt" || ! -f "${LOG_DIR}/results.json" ]]; then
    if [[ "${RC}" -eq 124 || "${RC}" -eq 137 ]]; then
        REASON="Verifier timed out after 560s subprocess guard (rc=${RC})"
    else
        REASON="Verifier exited unexpectedly without writing results (rc=${RC})"
    fi
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "grader_execution", "name": "verifier_completed", "passed": false, "detail": "${REASON}"}]
}
EOF
    printf "0.0\n" > "${LOG_DIR}/reward.txt"
fi

exit 0
