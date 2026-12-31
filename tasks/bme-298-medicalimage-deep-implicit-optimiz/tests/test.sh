#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_CLEANUP_DIR=""
cleanup() {
    if [ -n "${TMP_CLEANUP_DIR}" ] && [ -d "${TMP_CLEANUP_DIR}" ]; then
        rm -rf "${TMP_CLEANUP_DIR}"
    fi
}
trap cleanup EXIT

python3 /tests/verify_main.py
rc=$?

if [ $rc -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    echo "0.0" > /logs/verifier/reward.txt
    if [ ! -f /logs/verifier/results.json ]; then
        cat > /logs/verifier/results.json <<'EOF'
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_error": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"id": "verifier_runtime", "family": "verifier_error", "passed": false, "detail": "verify_main exited abnormally"}]}
EOF
    fi
fi

exit 0
