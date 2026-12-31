#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme_verify_XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_DIR}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! python3 "${SCRIPT_DIR}/verify.py"; then
    if [[ ! -f /logs/verifier/reward.txt ]]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [[ ! -f /logs/verifier/results.json ]]; then
        cat > /logs/verifier/results.json <<'EOF'
{
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runtime", "name": "verifier_exit_nonzero", "passed": false, "detail": "verify.py exited non-zero"}]
}
EOF
    fi
fi

exit 0
