#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMPDIR_VER="$(mktemp -d /tmp/bme_verify_XXXXXX)"

cleanup() {
    rm -rf "$TMPDIR_VER"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

timeout -k 5 595 python3 /tests/verify_hidden.py --tmpdir "$TMPDIR_VER" --out-dir /logs/verifier
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F0_verifier_harness": {"pass": 0, "fail": 1, "total": 1}},
  "cases": [{"family": "F0_verifier_harness", "name": "verifier_execution", "pass": false, "detail": "verifier exited with code ${rc} without writing results"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
