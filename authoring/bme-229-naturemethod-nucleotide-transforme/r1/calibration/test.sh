#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_GUARD="$(mktemp -d /tmp/cache_guard_XXXXXX)"
cleanup() {
    rm -rf "${TMP_GUARD}" /tmp/cache_iso_* 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

rm -f /logs/verifier/results.json /logs/verifier/reward.txt
timeout 580s python3 /tests/verify.py >"${TMP_GUARD}/stdout.log" 2>"${TMP_GUARD}/stderr.log"
RC=$?

if [[ ! -f /logs/verifier/results.json || ! -f /logs/verifier/reward.txt ]]; then
    ERR_MSG="verifier failed or timed out (rc=${RC})"
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}},
  "metrics": {},
  "cases": [{"family": "runtime", "name": "verifier_execution", "passed": false, "detail": "${ERR_MSG}"}],
  "reward": 0.0
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
