#!/usr/bin/env bash
set -uo pipefail

VERIFIER_DIR="/logs/verifier"
mkdir -p "${VERIFIER_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme_verify_XXXXXX)"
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

RESULTS_JSON="${VERIFIER_DIR}/results.json"
REWARD_TXT="${VERIFIER_DIR}/reward.txt"

rm -f "$RESULTS_JSON" "$REWARD_TXT"
python3 /tests/evaluate.py \
    --workspace /workspace \
    --out-json "${RESULTS_JSON}" \
    --out-reward "${REWARD_TXT}"
RC=$?

if [[ ! -s "${RESULTS_JSON}" || ! -s "${REWARD_TXT}" ]]; then
    cat > "${RESULTS_JSON}" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "evaluator_execution", "family": "grader_runtime", "passed": false, "detail": "Evaluator exited with code ${RC} without writing results."}]
}
EOF
    printf "0.0\n" > "${REWARD_TXT}"
fi

exit 0
