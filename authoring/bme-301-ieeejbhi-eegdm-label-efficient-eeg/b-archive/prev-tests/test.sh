#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme301-verify.XXXXXX)"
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
export TMPDIR="${TMP_DIR}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
timeout -k 10 1185 python3 "${SCRIPT_DIR}/verify_hidden.py"
RC=$?
set -e

if [ "${RC}" -ne 0 ] || [ ! -f "${LOG_DIR}/results.json" ] || [ ! -f "${LOG_DIR}/reward.txt" ]; then
    REASON="Verifier exited with code ${RC}"
    if [ "${RC}" -eq 124 ] || [ "${RC}" -eq 137 ]; then
        REASON="Verifier timed out or was killed by watchdog (exit ${RC})"
    fi
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runtime", "name": "verifier_execution", "passed": false, "detail": "${REASON}"}]
}
EOF
    printf "0.0\n" > "${LOG_DIR}/reward.txt"
    echo "Verifier failed: ${REASON}"
fi

exit 0
