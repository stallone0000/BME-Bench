#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

cleanup() {
    # Temporary staging directories are cleaned up by verify.py; ensure no stray temp files remain
    rm -rf /tmp/bme210_verify_* 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 -u "${SCRIPT_DIR}/verify.py"; then
    if [[ ! -f /logs/verifier/reward.txt ]]; then
        printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_crash": {"passed": false}}, "cases": [{"id": "verifier_crash", "family": "verifier_crash", "passed": false, "detail": "verify.py exited abnormally"}]}\n' > /logs/verifier/results.json
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi

exit 0
