#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMPDIR_WORK="$(mktemp -d /tmp/bme198-verify-XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

export TMPDIR="$TMPDIR_WORK"
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify_suite.py
STATUS=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi

if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runtime_crash", "case": "verifier_execution", "passed": false, "details": {"exit_code": ${STATUS}}}],
  "summary": {"reward": 0.0, "exit_code": ${STATUS}}
}
EOF
fi

exit 0
