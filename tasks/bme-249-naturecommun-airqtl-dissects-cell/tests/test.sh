#!/usr/bin/env bash
set -euo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

STAGE_DIR="$(mktemp -d /tmp/bmebench_stage_XXXXXX)"
export BME_STAGE_DIR="${STAGE_DIR}"

cleanup() {
    if [[ -n "${STAGE_DIR:-}" && -d "${STAGE_DIR}" ]]; then
        chmod -R u+w "${STAGE_DIR}" 2>/dev/null || true
        rm -rf "${STAGE_DIR}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# Protect hidden test directory from unprivileged worker uid 65534
if [[ "$(id -u)" -eq 0 ]]; then
    chmod 700 /tests 2>/dev/null || true
    chmod 600 /tests/verify.py 2>/dev/null || true
fi

set +e
timeout -k 10 580 python3 -B /tests/verify.py
rc=$?
set -e

if [[ ! -f "${LOG_DIR}/reward.txt" || ! -f "${LOG_DIR}/results.json" ]]; then
    reason="verifier_error_exit_${rc}"
    if [[ "${rc}" -eq 124 || "${rc}" -eq 137 ]]; then
        reason="verifier_watchdog_timeout_580s"
    fi
    printf '0.0\n' > "${LOG_DIR}/reward.txt"
    python3 -c '
import json, sys
out = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
    "cases": [{"name": "verifier_execution", "family": "fatal", "passed": False, "detail": sys.argv[1]}],
}
with open("/logs/verifier/results.json", "w") as f:
    json.dump(out, f, indent=2)
' "${reason}"
fi

exit 0
