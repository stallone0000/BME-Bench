#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme-verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=1
export VERIFIER_WORKSPACE="${VERIFIER_WORKSPACE:-/workspace}"
export VERIFIER_LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

timeout --signal=TERM --kill-after=15 570 \
    python3 "${SCRIPT_DIR}/run_grader.py"
RC=$?

if [[ ! -f "${VERIFIER_LOG_DIR}/reward.txt" ]] || [[ ! -f "${VERIFIER_LOG_DIR}/results.json" ]]; then
    cat > "${VERIFIER_LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "grader_crash_or_timeout", "family": "grader_runtime", "passed": false, "details": {"exit_code": ${RC}}}]
}
EOF
    printf "0.0\n" > "${VERIFIER_LOG_DIR}/reward.txt"
fi

exit 0
