#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_RUN_DIR="$(mktemp -d /tmp/bme185-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_RUN_DIR"
}
trap cleanup EXIT

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export VERIFY_WORKSPACE=/workspace
export VERIFY_LOG_DIR=/logs/verifier
export PYTHONPATH=/workspace:/tests

cd "$TMP_RUN_DIR"
python3 /tests/verify_submission.py
RC=$?

if [ "$RC" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat <<EOF > /logs/verifier/results.json
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "worker_crash_or_timeout", "family": "runtime", "passed": false, "detail": {"exit_code": $RC}}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
