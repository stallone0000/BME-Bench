#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_GUARD=$(mktemp -d /tmp/bme211_guard_XXXXXX)
cleanup() {
    rm -rf "$TMP_GUARD" /tmp/bme211_verify_* 2>/dev/null || true
}
trap cleanup EXIT

python3 /tests/verify.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_crash": {"total": 1, "passed": 0, "failed": 1}},
  "cases": [{"family": "verifier_crash", "name": "verify_py_exit", "passed": false, "detail": "verify.py exited with rc=${rc} without writing outputs"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
