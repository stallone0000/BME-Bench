#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/verify_volume.XXXXXX)"
cleanup() {
  rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

if python3 /tests/verify.py --workdir "${TMP_WORK}" --out-dir /logs/verifier; then
  exit 0
else
  # Guarantee valid reward.txt and results.json even if verify.py exited unexpectedly.
  if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
  fi
  if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<'EOF'
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"verifier_crash": {"pass": 0, "fail": 1}}, "cases": [{"name": "verifier_execution", "family": "verifier_crash", "passed": false, "detail": "verifier exited abnormally"}]}
EOF
  fi
  exit 0
fi
