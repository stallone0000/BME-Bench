#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export VERIFIER_LOG_DIR="/logs/verifier"

mkdir -p "$VERIFIER_LOG_DIR"

TMPDIR_VERIFY="$(mktemp -d /tmp/verify-bme220-XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIFY"
}
trap cleanup EXIT

cd /workspace
timeout -k 10 585 python3 /tests/verify_hidden.py </dev/null
rc=$?

if [ ! -f "$VERIFIER_LOG_DIR/reward.txt" ] || [ ! -f "$VERIFIER_LOG_DIR/results.json" ]; then
    cat > "$VERIFIER_LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"harness": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "harness", "name": "runner_crash_or_timeout", "passed": false, "detail": "exit_code=${rc}"}]
}
EOF
    printf "0.0\n" > "$VERIFIER_LOG_DIR/reward.txt"
fi

exit 0
