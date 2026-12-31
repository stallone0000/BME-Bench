#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1

rm -f "${LOG_DIR}/reward.txt" "${LOG_DIR}/results.json"

timeout -k 10 1170 python3 -I /tests/verify.py
rc=$?

if [[ ! -f "${LOG_DIR}/reward.txt" || ! -f "${LOG_DIR}/results.json" ]]; then
    if [[ "${rc}" -eq 124 || "${rc}" -eq 137 ]]; then
        detail="verify.py timed out after 1170s (exit code ${rc})"
        case_id="resource:wall_clock_timeout"
        fam="pooled_and_resource_budgets"
    else
        detail="verify.py exited with code ${rc} without writing outputs"
        case_id="verifier:crash"
        fam="integrity_and_interface"
    fi
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {
    "${fam}": {"total": 1, "pass": 0, "fail": 1, "passed": false}
  },
  "cases": [
    {"id": "${case_id}", "family": "${fam}", "passed": false, "detail": "${detail}"}
  ]
}
EOF
    printf '0.0\n' > "${LOG_DIR}/reward.txt"
fi

exit 0
