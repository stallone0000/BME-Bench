#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme123_test_XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}" /tmp/bme123_verify_* 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout -k 10 580 python3 /tests/verify_blind.py --workspace /workspace --out-dir /logs/verifier
RC=$?

if [[ ${RC} -ne 0 ]] || [[ ! -s /logs/verifier/reward.txt ]] || [[ ! -s /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "verifier_runtime", "name": "verifier_exit", "passed": false, "detail": "verify_blind.py exited with code ${RC}"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
