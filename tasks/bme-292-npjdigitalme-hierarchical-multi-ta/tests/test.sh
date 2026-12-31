#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OMP_NUM_THREADS=2
export TORCH_NUM_THREADS=2

TMP_WORK="$(mktemp -d /tmp/bme292_verify_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

timeout 550 python3 /tests/verify.py
RC=$?

if [[ ! -f /logs/verifier/results.json ]] || [[ ! -f /logs/verifier/reward.txt ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "execution", "name": "verifier_run", "passed": false, "detail": "Verifier exited with code ${RC} without writing results"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
