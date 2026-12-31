#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/verify_bme326.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export NVIDIA_VISIBLE_DEVICES=void

python3 /tests/verify_bme326.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat <<EOF > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"runner_error": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runner_error", "name": "verifier_exit", "pass": false, "detail": "exit_code=$rc"}]
}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
