#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cleanup() {
    rm -rf /tmp/bme_verify_* 2>/dev/null || true
}
trap cleanup EXIT

# Protect hidden verifier files from unprivileged candidate runner processes
chmod 700 "${TESTS_DIR}" 2>/dev/null || true

set +e
python3 "${TESTS_DIR}/verify.py"
RC=$?
set -e

if [[ ! -f "${LOG_DIR}/reward.txt" || ! -f "${LOG_DIR}/results.json" ]]; then
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "summary": {"error": "verify.py exited with status ${RC} without writing outputs"},
  "cases": [{"family": "verifier_runtime", "name": "verifier_execution", "passed": false, "detail": "exit code ${RC}"}]
}
EOF
    printf "0.0\n" > "${LOG_DIR}/reward.txt"
fi

exit 0
