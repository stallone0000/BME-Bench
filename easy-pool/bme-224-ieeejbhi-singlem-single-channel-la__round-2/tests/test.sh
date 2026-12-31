#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier

TMP_GUARD_DIR="$(mktemp -d /tmp/bme224_testsh_XXXXXX)"
cleanup() {
    rm -rf "$TMP_GUARD_DIR" /tmp/bme224_verify_* || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

set +e
python3 /tests/verify.py
RC=$?
set -e

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "grader_runtime", "name": "verify_py_execution", "passed": false, "details": {"returncode": $RC}}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
