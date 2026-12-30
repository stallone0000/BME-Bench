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

cleanup() {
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
