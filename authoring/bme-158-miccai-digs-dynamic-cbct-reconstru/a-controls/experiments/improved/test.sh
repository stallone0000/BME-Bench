#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
rm -f /logs/verifier/results.json /logs/verifier/reward.txt

TMP_WORK="$(mktemp -d /tmp/cbct4d_testsh_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-2}"
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python3 /tests/run_verifier.py
RC=$?

if [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_runner", "family": "verifier_crash", "passed": false, "error": "run_verifier exited with code ${RC}"}]
}
EOF
fi

if [[ ! -f /logs/verifier/reward.txt ]]; then
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
