#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

# Restrict /tests to root-only so uid 65534 worker cannot inspect verifier code
chmod 700 /tests 2>/dev/null || true

TMP_CLEANUP=()
cleanup() {
    for p in "${TMP_CLEANUP[@]:-}"; do
        [ -n "$p" ] && rm -rf "$p" 2>/dev/null || true
    done
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

python3 /tests/verify.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_harness": {"total": 1, "pass": 0, "fail": 1, "passed": false}}, "cases": [{"family": "verifier_harness", "name": "runner_exit", "passed": false, "detail": "verify.py exited with code ${rc}"}]}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
