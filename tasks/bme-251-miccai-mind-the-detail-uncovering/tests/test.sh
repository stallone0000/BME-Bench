#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

cleanup() {
  if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
  fi
  if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<'EOF'
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"crash": {"pass": 0, "total": 1, "passed": false}}, "cases": [{"family": "crash", "name": "verifier_aborted", "passed": false, "detail": "verifier exited unexpectedly"}]}
EOF
  fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/run_verifier.py
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "0.0" > /logs/verifier/reward.txt
fi
exit 0
