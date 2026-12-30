#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

cleanup() {
    :
}
trap cleanup EXIT

if ! python3 -B /tests/verify.py; then
    if [ ! -f /logs/verifier/results.json ]; then
        cat > /logs/verifier/results.json <<'EOF'
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_crash/run", "family": "verifier_crash", "name": "run", "passed": false, "detail": "verify.py exited non-zero"}],
  "reward": 0.0
}
EOF
    fi
    echo "0.0" > /logs/verifier/reward.txt
fi

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
exit 0
