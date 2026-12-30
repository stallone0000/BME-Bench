#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

cleanup() {
    if [[ -f /workspace/src/.clt_engine.verifier_bak ]]; then
        mv -f /workspace/src/.clt_engine.verifier_bak /workspace/src/clt_engine || true
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONUNBUFFERED=1

python3 /tests/verify_all.py
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "verifier_crash", "name": "unhandled_exit", "passed": false, "detail": "verify_all.py exited with code ${rc}"}]}
EOF
fi

exit 0
