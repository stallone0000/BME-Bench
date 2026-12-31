#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

cleanup() {
    rm -rf /tmp/bme245_verify.* 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/run_verifier.py
RC=$?

if [[ $RC -ne 0 || ! -f /logs/verifier/reward.txt || ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"name": "verifier_runner", "family": "verifier_runtime", "passed": false, "detail": "run_verifier exited with code ${RC}"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
