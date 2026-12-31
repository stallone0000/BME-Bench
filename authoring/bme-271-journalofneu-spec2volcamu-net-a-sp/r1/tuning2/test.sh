#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMPDIR_VERIFIER="$(mktemp -d /tmp/verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIFIER"
}
trap cleanup EXIT

export TMPDIR="$TMPDIR_VERIFIER"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/run_verifier.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_exit", "family": "grader_runtime", "passed": false, "detail": "run_verifier.py exited with code ${rc} without writing reward.txt"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
