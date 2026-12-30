#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme246-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

python3 /tests/run_verifier.py
RC=$?

if [ "$RC" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F0_harness": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F0_harness", "name": "runner_exit", "passed": false, "detail": "run_verifier.py exited with code ${RC}"}],
  "reward": 0.0
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
