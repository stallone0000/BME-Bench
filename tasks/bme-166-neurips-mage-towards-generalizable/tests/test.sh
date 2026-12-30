#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/verify-eeg-XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export TMPDIR="$TMP_DIR"

RESULTS_JSON="/logs/verifier/results.json"
REWARD_TXT="/logs/verifier/reward.txt"

python3 /tests/verify_hidden.py \
    --workspace /workspace \
    --results "$RESULTS_JSON" \
    --reward "$REWARD_TXT"
rc=$?

if [[ $rc -ne 0 || ! -s "$REWARD_TXT" || ! -s "$RESULTS_JSON" ]]; then
    printf '0.0\n' > "$REWARD_TXT"
    cat > "$RESULTS_JSON" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_crash": {"pass": 0, "fail": 1, "passed": false}},
  "cases": [{"id": "verifier_runner", "family": "verifier_crash", "passed": false, "detail": "verifier_exit_code_${rc}"}]
}
EOF
fi

exit 0
