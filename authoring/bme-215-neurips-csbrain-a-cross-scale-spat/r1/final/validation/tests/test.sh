#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/verifier-XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_DIR"
export VERIFIER_WORKSPACE="/workspace"
export VERIFIER_LOG_DIR="/logs/verifier"

set +e
timeout -k 5s 1480s python3 /tests/run_verifier.py
rc=$?
set -e

if [ "$rc" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
    printf '{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "verifier_crash", "name": "worker_exit", "pass": false, "detail": {"exit_code": %d}}]}\n' "$rc" > /logs/verifier/results.json
fi

exit 0
