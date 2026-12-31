#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme269_test.XXXXXX)"

cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export TMPDIR="$TMP_WORK"

timeout -k 5 560 python3 /tests/verify.py
rc=$?

if [ "$rc" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    reason="verifier_exit_code_${rc}"
    if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
        reason="verifier_subprocess_timeout_560s"
    fi
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runtime", "name": "verifier_execution", "status": "fail", "detail": "${reason}"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
