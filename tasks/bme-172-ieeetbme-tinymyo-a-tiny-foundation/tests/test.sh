#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/results.json

TMP_DIR="$(mktemp -d /tmp/verifier_work.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT TERM INT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_DIR}"

timeout --signal=TERM --kill-after=10 572 python3 -B /tests/verify.py
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    if [[ "${rc}" -eq 124 || "${rc}" -eq 137 || "${rc}" -eq 143 ]]; then
        fail_family="F0_runtime_budget"
        fail_name="verifier_timeout"
        fail_reason="Verifier exceeded wall-clock runtime budget"
    else
        fail_family="F0_harness"
        fail_name="verifier_invocation"
        fail_reason="Verifier exited before writing results"
    fi
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"${fail_family}": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "${fail_family}", "name": "${fail_name}", "passed": false, "detail": {"exit_code": ${rc}, "reason": "${fail_reason}"}}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
