#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

TMPDIR_VERIFIER="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
cleanup() {
    rm -rf "${TMPDIR_VERIFIER}" 2>/dev/null || true
}
trap cleanup EXIT

export TMPDIR="${TMPDIR_VERIFIER}"

python3 /tests/verify.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"runtime_execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "runtime_execution", "name": "verifier_completed", "passed": false, "detail": "verify.py exited with code ${rc} without writing outputs"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
