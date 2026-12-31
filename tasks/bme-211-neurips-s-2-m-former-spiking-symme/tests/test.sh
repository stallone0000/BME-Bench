#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

cleanup() {
    rm -rf /tmp/bme211_verify_* 2>/dev/null || true
}
trap cleanup EXIT

if ! python3 /tests/verify.py; then
    if [ ! -f /logs/verifier/results.json ]; then
        cat <<'EOF' > /logs/verifier/results.json
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "verifier_crash", "name": "verify_py_exit", "pass": false, "detail": "verify.py exited non-zero"}]}
EOF
    fi
    echo "0.0" > /logs/verifier/reward.txt
fi

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
