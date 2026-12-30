#!/usr/bin/env bash
set -u

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"

cleanup() {
    rm -rf /tmp/bme_clean_* 2>/dev/null || true
}
trap cleanup EXIT

timeout -k 10 580s python3 /tests/grade.py /workspace "${LOG_DIR}"
rc=$?

if [ ! -f "${LOG_DIR}/reward.txt" ] || [ ! -f "${LOG_DIR}/results.json" ]; then
    echo "0.0" > "${LOG_DIR}/reward.txt"
    cat > "${LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "fatal_error": "Verifier process exited without output (rc=${rc})",
  "families": {"structural": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "structural", "name": "verifier_runtime", "passed": false, "detail": "rc=${rc}"}]
}
EOF
fi

exit 0
