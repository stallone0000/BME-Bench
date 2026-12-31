#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR=$(mktemp -d /tmp/bme182-verifier.XXXXXX)
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 -B /tests/grade.py
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"harness": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "harness", "name": "grader_crash", "passed": false, "detail": {"exit_code": ${RC}}}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
