#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMPDIR_VERIFIER="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIFIER"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export TMPDIR="$TMPDIR_VERIFIER"

python3 /tests/run_verifier.py
rc=$?

if [ "$rc" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    echo "0.0" > /logs/verifier/reward.txt
    if [ ! -f /logs/verifier/results.json ]; then
        cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_harness": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "verifier_harness", "name": "harness_crash", "passed": false, "detail": {"exit_code": $rc}}]
}
EOF
    fi
fi

exit 0
