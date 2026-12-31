#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

ORIG_TESTS_MODE=""
if [ -d /tests ]; then
    ORIG_TESTS_MODE="$(stat -c '%a' /tests 2>/dev/null || true)"
    chmod 700 /tests 2>/dev/null || true
fi

cleanup() {
    if [ -n "${ORIG_TESTS_MODE}" ] && [ -d /tests ]; then
        chmod "${ORIG_TESTS_MODE}" /tests 2>/dev/null || true
    fi
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        cat > /logs/verifier/results.json <<'EOF'
{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"verifier_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"verifier_crash","name":"verifier_execution","status":"fail","detail":"Verifier exited unexpectedly before writing results"}]}
EOF
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 -B /tests/run_verifier.py
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
exit 0
