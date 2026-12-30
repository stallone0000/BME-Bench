#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_RUN="$(mktemp -d /tmp/bme_verify_XXXXXX)"
cleanup() {
  rm -rf "$TMP_RUN"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1

timeout -k 10 560 python3 /tests/verify_b.py
RC=$?

if [[ ! -f "$LOG_DIR/results.json" || ! -f "$LOG_DIR/reward.txt" ]]; then
  cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"execution": {"passed": false, "pass": 0, "total": 1}},
  "meta": {"abort_reason": "verifier_timeout_or_crash", "exit_code": $RC},
  "cases": [{"family": "execution", "name": "verifier_completion", "passed": false, "detail": "verify_b.py exited with code $RC before writing results"}]
}
EOF
  printf '0.0\n' > "$LOG_DIR/reward.txt"
fi

exit 0
