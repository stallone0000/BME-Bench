#!/usr/bin/env bash
set -u -o pipefail

mkdir -p /logs/verifier

export OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

WORKDIR="$(mktemp -d /tmp/bme254_verify.XXXXXX)"
cleanup() {
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 -u "$TEST_DIR/verifier_main.py" "$WORKDIR"; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf "0.0\n" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1, "passed": false}}, "cases": [{"id": "verifier_crash", "family": "verifier_crash", "pass": false, "detail": "verifier_main.py exited nonzero"}]}\n' > /logs/verifier/results.json
    fi
fi

exit 0
