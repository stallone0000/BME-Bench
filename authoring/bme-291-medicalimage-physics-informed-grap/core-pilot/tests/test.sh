#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR/reward.txt" "$LOG_DIR/results.json"

TMP_DIR=""
cleanup() {
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

# Protect /tests from the unprivileged worker process while ensuring /workspace is readable
chmod 700 /tests 2>/dev/null || true
chmod 600 /tests/run_verifier.py 2>/dev/null || true
chmod -R a+rX /workspace 2>/dev/null || true

export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

# Run verifier with a hard 590s guard inside the 600s Harbor verifier timeout
timeout -k 5 590 python3 -B /tests/run_verifier.py
rc=$?

if [ "$rc" -eq 124 ] || [ ! -s "$LOG_DIR/reward.txt" ] || [ ! -s "$LOG_DIR/results.json" ]; then
  cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime_and_resources": {"pass": 0, "fail": 1}},
  "cases": [{"name": "verifier_timeout_or_abort", "family": "runtime_and_resources", "passed": false, "detail": "exit_code=$rc"}],
  "reward": 0.0
}
EOF
  printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0
