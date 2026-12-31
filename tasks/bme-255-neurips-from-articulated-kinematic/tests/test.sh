#!/usr/bin/env bash
set -u

OUT_DIR="/logs/verifier"
mkdir -p "$OUT_DIR"

TMP_WORK="$(mktemp -d /tmp/bme_verifier_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

# Protect hidden verifier files from the unprivileged worker subprocess (nobody)
if [ -d /tests ]; then
    chmod 700 /tests 2>/dev/null || true
    chmod 600 /tests/*.py 2>/dev/null || true
    chmod 700 /tests/test.sh 2>/dev/null || true
fi

# Ensure candidate workspace is readable by unprivileged worker
if [ -d /workspace ]; then
    chmod -R a+rX /workspace 2>/dev/null || true
fi

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

python3 /tests/verifier.py --out-dir "$OUT_DIR" --work-dir "$TMP_WORK"
rc=$?

if [ ! -f "$OUT_DIR/reward.txt" ]; then
    printf "0.0\n" > "$OUT_DIR/reward.txt"
fi
if [ ! -f "$OUT_DIR/results.json" ]; then
    printf '{"reward":0.0,"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime_error":{"pass":0,"fail":1,"passed":false}},"cases":[{"family":"runtime_error","name":"grader_crash","passed":false,"detail":"verifier exited rc=%d"}]}\n' "$rc" > "$OUT_DIR/results.json"
fi
exit 0
