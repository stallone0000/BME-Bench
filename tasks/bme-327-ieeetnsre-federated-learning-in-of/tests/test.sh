#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

cleanup() {
    # Ensure grader outputs always exist even on unexpected abort
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        cat <<'EOF' > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F01_integrity_and_antibypass": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "grader_runner", "family": "F01_integrity_and_antibypass", "passed": false, "detail": "verifier did not complete"}]
}
EOF
    fi
}
trap cleanup EXIT

python3 /tests/verify.py
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
exit 0
