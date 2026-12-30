#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

cleanup() {
    rm -rf /tmp/bme_src_* /tmp/bme_tgt_* 2>/dev/null || true
}
trap cleanup EXIT

if ! python3 /tests/verify.py; then
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "runtime", "name": "verifier_crash", "passed": false, "detail": "verify.py exited non-zero"}]}\n' > /logs/verifier/results.json
    fi
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi

exit 0
