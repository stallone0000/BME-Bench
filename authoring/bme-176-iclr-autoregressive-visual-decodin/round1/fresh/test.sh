#!/usr/bin/env bash
set -u -o pipefail

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"
RESULTS_JSON="${LOG_DIR}/results.json"
REWARD_TXT="${LOG_DIR}/reward.txt"

STAGE_DIR="$(mktemp -d /tmp/bme176_verify.XXXXXX)"
cleanup() {
    rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

echo "0.0" > "${REWARD_TXT}"

set +e
python3 /tests/verify.py \
    --workspace /workspace \
    --stage-dir "${STAGE_DIR}" \
    --results-json "${RESULTS_JSON}" \
    --reward-txt "${REWARD_TXT}"
rc=$?
set -e

if [ "${rc}" -ne 0 ] && [ ! -s "${RESULTS_JSON}" ]; then
    python3 -c "
import json, sys
out = {
    'counts': {'total': 1, 'pass': 0, 'fail': 1},
    'families': {'harness_execution': {'total': 1, 'pass': 0, 'fail': 1, 'passed': False}},
    'cases': [{'id': 'harness_crash', 'family': 'harness_execution', 'passed': False, 'detail': f'Verifier exited unexpectedly with rc={sys.argv[1]}'}],
}
with open(sys.argv[2], 'w') as f:
    json.dump(out, f, indent=2)
with open(sys.argv[3], 'w') as f:
    f.write('0.0\n')
" "${rc}" "${RESULTS_JSON}" "${REWARD_TXT}"
fi

if [ ! -s "${REWARD_TXT}" ]; then
    echo "0.0" > "${REWARD_TXT}"
fi

exit 0
