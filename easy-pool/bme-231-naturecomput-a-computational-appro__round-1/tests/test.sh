#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMPDIR_VERIF="$(mktemp -d /tmp/verif_XXXXXX)"
chmod 755 "$TMPDIR_VERIF"

TESTS_ORIG_MODE=""
WS_ORIG_MODE=""
if [ "$(id -u)" = "0" ]; then
    TESTS_ORIG_MODE="$(stat -c '%a' /tests 2>/dev/null || true)"
    WS_ORIG_MODE="$(stat -c '%a' /workspace 2>/dev/null || true)"
    chmod 700 /tests 2>/dev/null || true
    chmod 700 /workspace 2>/dev/null || true
fi

cleanup() {
    if [ -n "$TESTS_ORIG_MODE" ]; then
        chmod "$TESTS_ORIG_MODE" /tests 2>/dev/null || true
    fi
    if [ -n "$WS_ORIG_MODE" ]; then
        chmod "$WS_ORIG_MODE" /workspace 2>/dev/null || true
    fi
    rm -rf "$TMPDIR_VERIF"
}
trap cleanup EXIT

python3 /tests/verify_blind.py \
    --workspace /workspace \
    --out-dir /logs/verifier \
    --tmp-dir "$TMPDIR_VERIF"
RC=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    echo "0.0" > /logs/verifier/reward.txt
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F0_grader_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "grader_crash", "family": "F0_grader_runtime", "passed": false, "detail": "verifier exited with code ${RC}"}]
}
EOF
fi

exit 0
