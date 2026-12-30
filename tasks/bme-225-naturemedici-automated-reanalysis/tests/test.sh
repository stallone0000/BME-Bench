#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_DIR="$(mktemp -d /tmp/bme225-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMBA_CACHE_DIR="$TMP_DIR/numba_cache"

if ! python3 -B /tests/verify.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"reward":0.0,"counts":{"total":1,"pass":0,"fail":1},"families":{"grader_crash":{"passed":false,"total":1,"pass_count":0,"fail_count":1}},"cases":[{"name":"grader_crash","passed":false,"detail":"verify.py exited non-zero"}]}\n' > /logs/verifier/results.json
    fi
fi
exit 0
