#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
rm -f /logs/verifier/{reward.txt,results.json}

TMP_WORK=""
cleanup() {
    if [[ -n "${TMP_WORK}" && -d "${TMP_WORK}" ]]; then
        rm -rf "${TMP_WORK}"
    fi
}
trap cleanup EXIT

TMP_WORK="$(mktemp -d /tmp/cbct4d_verifier_XXXXXX)"
export TMPDIR="${TMP_WORK}"
export PYTHONPATH="/workspace:/tests:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

python3 /tests/verify_suite.py
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {}, "cases": [{"id": "runner", "passed": false, "error": "verify_suite exited with rc=%d"}]}\n' "${RC}" > /logs/verifier/results.json
fi

exit 0
