#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bmebench_verifier_XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "${SCRIPT_DIR}/verify_b.py"; then
    if [ ! -f "${LOG_DIR}/results.json" ]; then
        cat > "${LOG_DIR}/results.json" <<'EOF'
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "verifier_runner", "family": "verifier_crash", "passed": false, "detail": "verify_b.py exited non-zero"}]
}
EOF
    fi
    echo "0.0" > "${LOG_DIR}/reward.txt"
fi

if [ ! -f "${LOG_DIR}/reward.txt" ]; then
    echo "0.0" > "${LOG_DIR}/reward.txt"
fi
exit 0
