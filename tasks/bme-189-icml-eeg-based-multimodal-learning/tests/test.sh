#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OMP_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_WORK="$(mktemp -d /tmp/verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export TMPDIR="$TMP_WORK"

python3 /tests/verify.py
rc=$?

if [ ! -f "$LOG_DIR/results.json" ] || [ ! -f "$LOG_DIR/reward.txt" ]; then
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F0_verifier_harness": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F0_verifier_harness", "name": "verifier_execution", "passed": false, "detail": "Verifier exited with code ${rc} without writing results"}]
}
EOF
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0
