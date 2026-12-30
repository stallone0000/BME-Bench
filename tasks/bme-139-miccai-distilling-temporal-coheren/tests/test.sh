#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_ERR="$(mktemp /tmp/bme_verifier_err.XXXXXX)"
cleanup() {
    rm -f "$TMP_ERR"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify.py 2>"$TMP_ERR"
RC=$?

if [[ $RC -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    ERR_TAIL="$(tail -c 2000 "$TMP_ERR" | tr '\n' ' ' | sed 's/"/\\"/g')"
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"name": "verifier_crash", "family": "runtime", "passed": false, "detail": "rc=${RC} ${ERR_TAIL}"}]}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
