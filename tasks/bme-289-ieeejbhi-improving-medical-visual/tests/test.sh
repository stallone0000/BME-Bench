#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

python3 /tests/verifier.py
RC=$?

if [[ ${RC} -ne 0 ]] || [[ ! -f "${LOG_DIR}/reward.txt" ]] || [[ ! -f "${LOG_DIR}/results.json" ]]; then
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_runtime", "name": "verifier_exit", "pass": false, "detail": "verifier exited with code ${RC}"}]
}
EOF
    printf "0.0\n" > "${LOG_DIR}/reward.txt"
fi

exit 0
