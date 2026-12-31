#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_RUN_DIR="$(mktemp -d /tmp/bme_verify_XXXXXX)"
cleanup() {
    rm -rf "$TMP_RUN_DIR"
}
trap cleanup EXIT

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export VERIFIER_LOG_DIR="$LOG_DIR"
export CANDIDATE_WORKSPACE="/workspace"
export TMPDIR="$TMP_RUN_DIR"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! timeout --signal=TERM --kill-after=15 540 python3 "$SCRIPT_DIR/b_verify.py"; then
    if [ ! -f "$LOG_DIR/reward.txt" ]; then
        cat > "$LOG_DIR/results.json" <<'EOF'
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"integrity_and_contract": {"pass": 0, "fail": 1, "total": 1}},
  "cases": [{"family": "integrity_and_contract", "name": "verifier_timeout_or_crash", "pass": false, "detail": "Candidate timed out or crashed verifier"}]
}
EOF
        printf "0.0\n" > "$LOG_DIR/reward.txt"
    fi
fi

if [ ! -f "$LOG_DIR/reward.txt" ]; then
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi
exit 0
