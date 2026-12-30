#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cleanup() {
    chmod 755 "$SCRIPT_DIR" 2>/dev/null || true
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

if ! python3 "$SCRIPT_DIR/grader.py"; then
    if [[ ! -f /logs/verifier/reward.txt ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_error":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"grader_crash","family":"grader_error","passed":false,"detail":"grader.py exited non-zero"}]}\n' > /logs/verifier/results.json
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi

exit 0
