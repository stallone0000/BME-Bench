#!/usr/bin/env bash
set -u

# Small per-record solves share the two CPUs with neural inference.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOGDIR="/logs/verifier"
mkdir -p "$LOGDIR"

WORKDIR="$(mktemp -d /tmp/bme283_verify.XXXXXX)"
cleanup() {
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

export VERIFY_WORKSPACE="/workspace"
export VERIFY_WORKDIR="$WORKDIR"
export VERIFY_LOGDIR="$LOGDIR"

set +e
timeout --kill-after=15 560 python3 /tests/verify_bme283.py
RC=$?
set -e

if [ ! -f "$LOGDIR/reward.txt" ] || [ ! -f "$LOGDIR/results.json" ]; then
    cat > "$LOGDIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"execution": {"pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "execution", "name": "verifier_exit", "passed": false, "detail": "Verifier exited with code $RC before writing outputs (likely timeout or OOM)."}],
  "reward": 0.0
}
EOF
    printf "0.0\n" > "$LOGDIR/reward.txt"
fi

exit 0
