#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme169_verify_XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export TMPDIR="${TMP_DIR}"

python3 /tests/grader.py
rc=$?

if [ ! -f "${LOG_DIR}/results.json" ] || [ ! -f "${LOG_DIR}/reward.txt" ]; then
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runner": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "runner", "name": "grader_exit", "passed": false, "detail": "grader exited with code ${rc} without writing outputs"}]
}
EOF
    printf "0.0\n" > "${LOG_DIR}/reward.txt"
fi

exit 0
