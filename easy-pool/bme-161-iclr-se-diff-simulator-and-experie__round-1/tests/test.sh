#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme161-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_DIR"

cd /workspace || exit 0

if ! python3 /tests/run_verifier.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        cat <<'EOF' > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_crash", "name": "process_exit", "passed": false, "detail": "verifier exited non-zero without writing reward"}],
  "reward": 0.0
}
EOF
        printf "0.0\n" > /logs/verifier/reward.txt
    fi
fi

exit 0
