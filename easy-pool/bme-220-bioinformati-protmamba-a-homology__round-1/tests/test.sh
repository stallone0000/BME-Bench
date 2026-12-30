#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme-verify-XXXXXX)"

cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

# Run verifier in a fresh Python 3 process with outer guard slightly above 580s internal budget
timeout -k 5 588 python3 /tests/verify_b.py
RC=$?

if [[ ${RC} -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "driver_exit", "family": "verifier_runtime", "passed": false, "detail": "verifier exited with rc=${RC}"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
