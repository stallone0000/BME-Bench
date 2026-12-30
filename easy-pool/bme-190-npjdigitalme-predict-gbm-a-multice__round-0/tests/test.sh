#!/usr/bin/env bash
set -u

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_WORK="$(mktemp -d /tmp/bme190_verify.XXXXXX)"

cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

mkdir -p "$LOG_DIR"

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export VERIFIER_LOG_DIR="$LOG_DIR"
export BM_WORKSPACE="${BM_WORKSPACE:-/workspace}"

# Run isolated fresh Python 3 interpreter with tests dir on PYTHONPATH
set +e
timeout --signal=TERM --kill-after=15 585 \
    env PYTHONPATH="$TESTS_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -B "$TESTS_DIR/b_grader.py"
RC=$?
set -e

if [ "$RC" -ne 0 ] || [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
    REASON="verifier_exit_code_${RC}"
    if [ "$RC" -eq 124 ]; then
        REASON="verifier_timeout_585s"
    fi
    cat > "$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runtime", "name": "execution", "pass": false, "detail": "$REASON"}]
}
EOF
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0
