#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMPDIR_VERIFIER="$(mktemp -d /tmp/verify-XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIFIER"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMPDIR_VERIFIER"

set +e
python3 /tests/verify_suite.py
rc=$?
set -e

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "fatal", "name": "worker_exit", "pass": false, "detail": "Verifier exited with code $rc without writing results"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
