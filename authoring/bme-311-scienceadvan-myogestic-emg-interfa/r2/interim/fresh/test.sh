#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

TMP_DIR="$(mktemp -d /tmp/bme311-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export TMPDIR="$TMP_DIR"

cd /workspace || exit 0

python3 /tests/run_verifier.py > "$LOG_DIR/verifier.log" 2>&1
RC=$?

cat "$LOG_DIR/verifier.log"

if [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
    cat > "$LOG_DIR/results.json" <<EOF
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runner": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runner", "name": "verifier_exit_${RC}", "pass": false, "detail": "Verifier exited without writing outputs"}]
}
EOF
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0
