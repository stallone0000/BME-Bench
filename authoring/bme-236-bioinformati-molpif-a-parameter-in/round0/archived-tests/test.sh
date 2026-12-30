#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"
printf "0.0\n" > "$LOG_DIR/reward.txt"

TMPDIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMPDIR"
}
trap cleanup EXIT

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Build fresh hidden 12x168=2016 case suite + 24-case reversed determinism suite
python3 "$TESTS_DIR/build_suite.py" "$TMPDIR" > "$LOG_DIR/build_suite.log" 2>&1
BUILD_RC=$?
if [ "$BUILD_RC" -ne 0 ]; then
    echo "Hidden suite build failed with rc=$BUILD_RC" >&2
    exit 0
fi

# 2. Run candidate worker in isolated mode with 500s timeout
timeout --kill-after=10s 500s \
    python3 -I "$TESTS_DIR/worker.py" \
    "$TMPDIR/suite.npz" \
    "$TMPDIR/outputs_main.npz" \
    "$TMPDIR/audit_main.json" \
    > "$LOG_DIR/worker_main.log" 2>&1
WORKER_RC=$?

# 3. If main worker succeeded, run fresh isolated reversed-order determinism audit
DET_RC=1
if [ "$WORKER_RC" -eq 0 ]; then
    timeout --kill-after=10s 60s \
        python3 -I "$TESTS_DIR/worker.py" \
        "$TMPDIR/audit_rev.npz" \
        "$TMPDIR/outputs_rev.npz" \
        "$TMPDIR/audit_rev.json" \
        --no-audit \
        > "$LOG_DIR/worker_rev.log" 2>&1
    DET_RC=$?
fi

# 4. Run independent exact grader and write results.json + reward.txt
python3 "$TESTS_DIR/grade.py" "$TMPDIR" "$WORKER_RC" "$DET_RC" "$LOG_DIR" \
    > "$LOG_DIR/grade.log" 2>&1
GRADE_RC=$?

if [ "$GRADE_RC" -ne 0 ]; then
    echo "Grader exited with rc=$GRADE_RC" >&2
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0
