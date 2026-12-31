#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme269-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export TMPDIR="$TMP_DIR"

set +e
timeout -k 10 560 python3 -B -E -u /tests/verify.py
RC=$?
set -e

if [ "$RC" -ne 0 ] || [ ! -f /logs/verifier/results.json ] || [ ! -f /logs/verifier/reward.txt ]; then
    REASON="Verifier subprocess exited with code $RC"
    if [ "$RC" -eq 124 ]; then
        REASON="Verifier subprocess timed out after 560s"
    fi
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_runtime", "name": "subprocess_guard", "status": "fail", "detail": "$REASON"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
    echo "$REASON"
fi

exit 0
