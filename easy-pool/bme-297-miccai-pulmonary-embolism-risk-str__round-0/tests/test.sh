#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 -u /tests/run_verifier.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
  echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
  cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}}, "cases": [{"family": "runtime", "name": "verifier_driver", "passed": false, "detail": "run_verifier exited with code ${rc}"}]}
EOF
fi
exit 0
