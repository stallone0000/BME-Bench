#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_WORK=""
cleanup() {
    if [ -n "$TMP_WORK" ] && [ -d "$TMP_WORK" ]; then
        rm -rf "$TMP_WORK"
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 -u "$TEST_DIR/verifier.py"; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        cat > /logs/verifier/results.json <<'EOF'
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "verifier_crash", "name": "unexpected_error", "passed": false, "detail": "Verifier script exited nonzero"}]}
EOF
    fi
fi

exit 0
