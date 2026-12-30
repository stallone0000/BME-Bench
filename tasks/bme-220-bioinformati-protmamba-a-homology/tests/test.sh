#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

TMP_DIR=""
cleanup() {
  if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
    rm -rf "${TMP_DIR}"
  fi
}
trap cleanup EXIT

TMP_DIR="$(mktemp -d)"
export TMPDIR="${TMP_DIR}"

# Enforce documented CPU compute thread ceiling
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-2}"
export PYTHONDONTWRITEBYTECODE=1

rm -f "${LOG_DIR}/results.json" "${LOG_DIR}/reward.txt"

set +e
timeout -k 5 588 python3 /tests/run_verifier.py
RC=$?
set -e

if [[ ! -f "${LOG_DIR}/results.json" || ! -f "${LOG_DIR}/reward.txt" ]]; then
  cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"driver": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"id": "verifier_driver", "family": "driver", "passed": false, "detail": "Verifier exited abnormally with code ${RC}"}]
}
EOF
  printf "0.0\n" > "${LOG_DIR}/reward.txt"
fi

exit 0
