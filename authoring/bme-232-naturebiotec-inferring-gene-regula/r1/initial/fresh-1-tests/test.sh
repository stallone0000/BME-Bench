#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"
RESULTS_PATH="${LOG_DIR}/results.json"
REWARD_PATH="${LOG_DIR}/reward.txt"

TMP_WORK="$(mktemp -d /tmp/verify_work.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=1
export VERIFIER_WORKDIR="${TMP_WORK}"

# Run isolated verifier worker from temp directory so cwd is isolated from /tests and /workspace
set +e
(
    cd "${TMP_WORK}" && python3 /tests/verify_worker.py \
        --workspace /workspace \
        --results "${RESULTS_PATH}" \
        --reward "${REWARD_PATH}"
)
RC=$?
set -e

if [ "${RC}" -ne 0 ] || [ ! -s "${REWARD_PATH}" ] || [ ! -s "${RESULTS_PATH}" ]; then
    echo "0.0" > "${REWARD_PATH}"
    if [ ! -s "${RESULTS_PATH}" ]; then
        cat > "${RESULTS_PATH}" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {
    "worker_runtime": {"total": 1, "pass": 0, "fail": 1, "exit_code": ${RC}}
  },
  "cases": [
    {"id": "worker_runtime", "family": "worker_runtime", "passed": false, "detail": "Verifier worker terminated abnormally with exit code ${RC}"}
  ]
}
EOF
    fi
fi

exit 0
