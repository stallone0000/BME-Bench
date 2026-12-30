#!/usr/bin/env bash
set -u

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

mkdir -p /logs/verifier
WORKDIR="$(mktemp -d /tmp/verifier_work.XXXXXX)"

cleanup() {
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

python3 /tests/run_verify.py "$WORKDIR"
RC=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"verifier_error": {"total": 1, "pass": 0, "fail": 1, "passed": false}}, "cases": [{"family": "verifier_error", "name": "unexpected_exit", "passed": false, "detail": {"rc": $RC}}]}
EOF
fi

exit 0
