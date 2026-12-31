#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme248-verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export TMPDIR="${TMP_DIR}"

python3 /tests/verify_multiome.py < /dev/null
RC=$?

if [[ ! -s "${LOG_DIR}/reward.txt" ]]; then
    echo "0.0" > "${LOG_DIR}/reward.txt"
fi

if [[ ! -s "${LOG_DIR}/results.json" ]]; then
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "grader_crash", "family": "grader_runtime", "passed": false, "detail": "Verifier exited with code ${RC} without writing results.json"}]
}
EOF
fi

exit 0
