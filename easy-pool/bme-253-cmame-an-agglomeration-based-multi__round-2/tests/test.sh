#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

cleanup() {
    rm -rf /tmp/bme253_verify_* 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

# Ensure grading directory is not readable by unprivileged user nobody
chmod 700 /tests 2>/dev/null || true

python3 /tests/run_verifier.py || true

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    echo '{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "verifier_runtime", "name": "crash", "passed": false, "detail": {}}]}' > /logs/verifier/results.json
fi
exit 0
