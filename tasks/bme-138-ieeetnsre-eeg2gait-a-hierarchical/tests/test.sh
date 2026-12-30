#!/usr/bin/env bash
set -u

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme138_test_XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TMPDIR="${TMP_DIR}"

set +e
python3 /tests/run_verifier.py
RC=$?
set -e

if [ ! -f "${LOG_DIR}/reward.txt" ] || [ ! -f "${LOG_DIR}/results.json" ]; then
    echo "0.0" > "${LOG_DIR}/reward.txt"
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"submission_integrity": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "submission_integrity", "id": "runner_crash", "pass": false, "detail": "Verifier exited with code ${RC} without writing results"}]
}
EOF
fi

exit 0
