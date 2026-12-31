#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme241-verify.XXXXXX)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export VERIFIER_LOG_DIR="/logs/verifier"

python3 /tests/verify_hidden.py
rc=$?

if [[ $rc -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
  cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"id": "verifier_crash", "family": "verifier_crash", "passed": false, "detail": "verify_hidden.py exited with code ${rc}"}],
  "reward": 0.0
}
EOF
  echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
