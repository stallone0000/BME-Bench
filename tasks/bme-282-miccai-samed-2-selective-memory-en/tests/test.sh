#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

TMP_WORK="$(mktemp -d /tmp/bme_verifier_XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

python3 /tests/verify.py
rc=$?

if [[ ${rc} -ne 0 ]] || [[ ! -f "${LOG_DIR}/reward.txt" ]] || [[ ! -f "${LOG_DIR}/results.json" ]]; then
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"grader_execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "grader_execution", "name": "verifier_runner", "passed": false, "detail": "verify.py exited with rc=${rc}"}]
}
EOF
    printf "0.0\n" > "${LOG_DIR}/reward.txt"
fi

exit 0
