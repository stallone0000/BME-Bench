#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/verify-bme238.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_WORK"

python3 /tests/grade.py
rc=$?

if [[ $rc -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "grader_runtime", "name": "verifier_exit", "passed": false, "detail": "grader exited with code ${rc}"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
