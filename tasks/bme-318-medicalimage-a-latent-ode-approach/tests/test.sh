#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMPDIR="$(mktemp -d /tmp/verifier_work.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 -B /tests/verify_submission.py \
    --workspace /workspace \
    --workdir "$TMPDIR" \
    --out-json /logs/verifier/results.json \
    --out-reward /logs/verifier/reward.txt
RC=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "verifier_driver_crash", "family": "grader_runtime", "passed": false, "detail": "verify_submission.py exited with code $RC without writing results.json"}]
}
EOF
fi

exit 0
