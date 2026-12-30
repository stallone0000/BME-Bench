#!/usr/bin/env bash
set -u

LOG_DIR="${BME_LOG_DIR:-/logs/verifier}"
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme171_grader.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_DIR}"

set +e
timeout --signal=TERM --kill-after=10 570 python3 "${TESTS_DIR}/verify.py"
RC=$?
set -e

if [[ ! -f "${LOG_DIR}/reward.txt" || ! -f "${LOG_DIR}/results.json" ]]; then
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"H00_hard_checks": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "H00_hard_checks", "name": "grader_timeout_or_abort", "passed": false, "detail": "verify.py exited with rc=${RC}"}],
  "reward": 0.0
}
EOF
    printf "0.0\n" > "${LOG_DIR}/reward.txt"
fi

exit 0
