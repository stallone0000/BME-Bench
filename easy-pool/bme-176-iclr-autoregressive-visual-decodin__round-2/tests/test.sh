#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

cleanup() {
    rm -rf /tmp/bme176_stage_* 2>/dev/null || true
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 -u /tests/run_verify.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"F_fatal": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "F_fatal", "name": "verifier_runner_exit", "passed": false, "detail": "run_verify.py exited with code ${rc} without writing results"}]}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
