#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMPDIR_VERIFIER="/tmp/bme161_verify_$$"
mkdir -p "$TMPDIR_VERIFIER"

cleanup() {
    rm -rf "$TMPDIR_VERIFIER"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export TMPDIR="$TMPDIR_VERIFIER"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "$SCRIPT_DIR/run_verifier.py"; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {}, "cases": [{"id": "runner:nonzero_exit", "family": "runtime", "passed": false, "detail": "run_verifier.py exited non-zero"}]}\n' > /logs/verifier/results.json
    fi
fi

exit 0
