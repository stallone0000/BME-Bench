#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme191-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

timeout 540 python3 /tests/verify_suite.py >"$TMP_WORK/verifier.stdout" 2>"$TMP_WORK/verifier.stderr"
rc=$?

if [[ ! -f /logs/verifier/reward.txt || ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_harness": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"name": "verifier_execution", "family": "verifier_harness", "passed": false, "detail": {"exit_code": $rc}}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
