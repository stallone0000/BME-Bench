#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMPDIR_VERIFIER="$(mktemp -d)"

cleanup() {
    rm -rf "$TMPDIR_VERIFIER"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMPDIR_VERIFIER"

set +e
python3 /tests/run_verifier.py
rc=$?
set -e

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "candidate_or_runner_crash", "family": "F_crash", "passed": false, "detail": "run_verifier.py exited with code ${rc} without writing outputs"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
