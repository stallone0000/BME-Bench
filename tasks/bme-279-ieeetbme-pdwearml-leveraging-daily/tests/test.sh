#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme_verify_XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify.py
RC=$?

if [[ ! -f /logs/verifier/results.json ]] || [[ ! -f /logs/verifier/reward.txt ]]; then
    cat <<EOF > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "verifier_execution", "family": "verifier_crash", "status": "fail", "detail": "verify.py exited with code $RC without writing outputs"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
