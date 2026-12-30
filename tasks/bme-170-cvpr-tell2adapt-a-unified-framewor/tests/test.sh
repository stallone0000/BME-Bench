#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme_verify_XXXXXX)"

cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export BME_WORKSPACE=/workspace
export BME_LOG_DIR=/logs/verifier

python3 /tests/evaluate.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<'EOF'
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_fallback": {"passed": false, "pass": 0, "total": 1}},
  "cases": [{"id": "verifier_missing_output", "family": "verifier_fallback", "passed": false, "detail": "evaluate.py exited without writing results.json"}]
}
EOF
fi

exit 0
