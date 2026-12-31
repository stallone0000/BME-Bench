#!/usr/bin/env bash
set -u -o pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"
TMP_WORK="$(mktemp -d /tmp/bme_verifier_XXXXXX)"

cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

timeout --kill-after=10 560 python3 /tests/run_eval.py
EXIT_CODE=$?

if [[ "${EXIT_CODE}" -ne 0 || ! -s "${LOG_DIR}/results.json" || ! -s "${LOG_DIR}/reward.txt" ]]; then
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {
    "F00_runtime_execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}
  },
  "cases": [
    {
      "family": "F00_runtime_execution",
      "name": "evaluator_process_exit",
      "passed": false,
      "detail": "Evaluator terminated abnormally with exit code ${EXIT_CODE} (crash, OOM, or timeout)"
    }
  ]
}
EOF
    printf "0.0\n" > "${LOG_DIR}/reward.txt"
fi

exit 0
