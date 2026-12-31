#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/verifier.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_DIR}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "${SCRIPT_DIR}/verify.py" \
    --workspace /workspace \
    --out-json /logs/verifier/results.json \
    --out-reward /logs/verifier/reward.txt; then
    if [ ! -f /logs/verifier/results.json ]; then
        cat <<'EOF' > /logs/verifier/results.json
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"F00_runner": {"total": 1, "pass": 0, "fail": 1, "passed": false}}, "cases": [{"family": "F00_runner", "name": "verifier_exit_nonzero", "passed": false, "detail": "verify.py exited nonzero"}]}
EOF
    fi
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
fi

exit 0
