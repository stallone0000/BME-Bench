#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/verify_work.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1

RC=0
timeout 560 python3 /tests/verifier.py \
    --workspace /workspace \
    --data /tests/data \
    --output-dir /logs/verifier \
    --work-dir "$TMP_WORK" || RC=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_execution", "family": "grader_runtime", "passed": false, "detail": "verifier exited with code ${RC}"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
