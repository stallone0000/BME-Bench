#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export VERIFIER_LOG_DIR="/logs/verifier"

mkdir -p "${VERIFIER_LOG_DIR}"

TMP_RUN_DIR="$(mktemp -d /tmp/bme_test_sh_XXXXXX)"
cleanup() {
    rm -rf "${TMP_RUN_DIR}"
}
trap cleanup EXIT

python3 /tests/run_verifier.py
rc=$?

# Guarantee reward.txt and results.json exist even if Python crashed hard (e.g., SIGSEGV/OOM)
if [ ! -f "${VERIFIER_LOG_DIR}/reward.txt" ] || [ ! -f "${VERIFIER_LOG_DIR}/results.json" ]; then
    cat > "${VERIFIER_LOG_DIR}/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_crash_guard": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_crash_guard", "id": "python_process", "pass": false, "detail": "verifier subprocess exited with code ${rc}"}]
}
EOF
    echo "0.0" > "${VERIFIER_LOG_DIR}/reward.txt"
fi

exit 0
