#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_DIR="$(mktemp -d /tmp/bme_verify.XXXXXX)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export BM_WORKSPACE="/workspace"
export BM_LOG_DIR="$LOG_DIR"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
timeout --signal=TERM --kill-after=15 540 python3 "${SCRIPT_DIR}/hidden_grader.py"
RC=$?
set -e

if [ ! -f "${LOG_DIR}/reward.txt" ] || [ ! -f "${LOG_DIR}/results.json" ]; then
  REASON="grader_exited_without_output_rc_${RC}"
  if [ "$RC" -eq 124 ] || [ "$RC" -eq 137 ]; then
    REASON="verifier_timeout_540s_rc_${RC}"
  fi
  cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {
    "runtime_safety": {"total": 1, "pass": 0, "fail": 1}
  },
  "cases": [
    {"name": "verifier_execution", "family": "runtime_safety", "pass": false, "detail": "${REASON}"}
  ]
}
EOF
  printf '0.0\n' > "${LOG_DIR}/reward.txt"
fi

exit 0
