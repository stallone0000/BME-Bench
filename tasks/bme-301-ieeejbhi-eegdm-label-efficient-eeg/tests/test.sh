#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme-verifier-XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_WORK"

cd /workspace || {
    echo "0.0" > /logs/verifier/reward.txt
    echo '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{},"cases":[{"id":"workspace_missing","family":"setup","status":"fail","details":"/workspace missing"}]}' > /logs/verifier/results.json
    exit 0
}

timeout --signal=TERM --kill-after=10 585s python3 /tests/run_verifier.py
rc=$?

if [ "$rc" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_execution", "family": "runtime", "status": "fail", "details": "Verifier exited with status ${rc} (crash or timeout)"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
