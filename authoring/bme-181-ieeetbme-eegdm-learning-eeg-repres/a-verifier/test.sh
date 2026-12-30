#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme_verify_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 -I -B /tests/run_verifier.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F00_verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F00_verifier_crash", "id": "runner_exit", "pass": false, "detail": "run_verifier exited with code ${rc} without writing outputs"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
