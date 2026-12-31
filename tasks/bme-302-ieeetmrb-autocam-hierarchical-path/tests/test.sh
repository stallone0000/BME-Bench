#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

STAGE_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/grader.py \
    --workspace /workspace \
    --stage "${STAGE_DIR}" \
    --out-dir /logs/verifier
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"grader_crash","id":"grader_exit","pass":false,"detail":{"rc":%d}}]}\n' "${RC}" > /logs/verifier/results.json
fi

exit 0
