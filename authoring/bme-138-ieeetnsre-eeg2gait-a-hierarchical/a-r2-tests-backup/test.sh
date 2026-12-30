#!/usr/bin/env bash
set -u

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "${LOG_DIR}"

TMP_BASE="$(mktemp -d -t verifier_run_XXXXXX)"
cleanup() {
    rm -rf "${TMP_BASE}" || true
}
trap cleanup EXIT

export TMPDIR="${TMP_BASE}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

set +e
python3 /tests/run_verifier.py
RC=$?
set -e

if [ "${RC}" -ne 0 ] || [ ! -f "${LOG_DIR}/reward.txt" ] || [ ! -f "${LOG_DIR}/results.json" ]; then
    printf '0.0\n' > "${LOG_DIR}/reward.txt"
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F0_verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "F0_verifier_runtime", "name": "verifier_execution", "passed": false, "detail": "run_verifier exited with status ${RC}"}]
}
EOF
fi
exit 0
