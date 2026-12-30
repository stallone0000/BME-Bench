#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

ISO_DIR="$(mktemp -d /tmp/verify-cine-XXXXXX)"
cleanup() {
    rm -rf "${ISO_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export VERIFIER_WORKSPACE="/workspace"
export VERIFIER_ISO_DIR="${ISO_DIR}"
export VERIFIER_LOG_DIR="${LOG_DIR}"

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "${TEST_DIR}/grade.py"; then
    echo "0.0" > "${LOG_DIR}/reward.txt"
    if [ ! -f "${LOG_DIR}/results.json" ]; then
        printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "error": "grade_nonzero_exit"}\n' > "${LOG_DIR}/results.json"
    fi
fi

if [ ! -f "${LOG_DIR}/reward.txt" ]; then
    echo "0.0" > "${LOG_DIR}/reward.txt"
fi
exit 0
