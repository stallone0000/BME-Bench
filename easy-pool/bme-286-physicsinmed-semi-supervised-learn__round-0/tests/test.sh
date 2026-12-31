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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "${SCRIPT_DIR}/verifier_core.py"; then
    if [ ! -f /logs/verifier/results.json ]; then
        cat <<'EOF' > /logs/verifier/results.json
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"crash": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"name": "verifier_crash", "family": "crash", "passed": false, "detail": "verifier_core.py exited nonzero"}]}
EOF
    fi
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
fi

exit 0
