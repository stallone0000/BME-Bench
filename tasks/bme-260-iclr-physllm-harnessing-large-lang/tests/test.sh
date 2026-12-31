#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

WORK_DIR="$(mktemp -d /tmp/verifier_work.XXXXXX)"
cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "${TESTS_DIR}/evaluate.py" "${WORK_DIR}"; then
    if [ ! -f "${LOG_DIR}/reward.txt" ]; then
        printf '0.0\n' > "${LOG_DIR}/reward.txt"
    fi
    if [ ! -f "${LOG_DIR}/results.json" ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_error":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"grader_error","name":"evaluate_crash","passed":false,"detail":"evaluate.py exited non-zero"}]}\n' > "${LOG_DIR}/results.json"
    fi
fi

exit 0
