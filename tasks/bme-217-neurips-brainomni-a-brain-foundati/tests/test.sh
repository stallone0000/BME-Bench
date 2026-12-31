#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

cleanup() {
    rm -rf /tmp/bme217_verify_* 2>/dev/null || true
}
trap cleanup EXIT

if ! python3 /tests/verifier.py --workspace /workspace --ref /opt/array --out-dir /logs/verifier; then
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "verifier", "name": "crash", "passed": false, "details": {"error": "verifier exited non-zero"}}]}\n' > /logs/verifier/results.json
    fi
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi

exit 0
