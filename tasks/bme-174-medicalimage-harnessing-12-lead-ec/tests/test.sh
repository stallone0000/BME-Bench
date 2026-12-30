#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/verifier.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify.py
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"F00_harness": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "F00_harness", "name": "verifier_crash_or_timeout", "passed": false, "detail": "verify.py exited with code ${rc}"}]}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
