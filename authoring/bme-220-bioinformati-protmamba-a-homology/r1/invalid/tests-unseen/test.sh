#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/workspace${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme220-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

cd /workspace || exit 0

set +e
python3 /tests/verify_hidden.py
RC=$?
set -e

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat <<EOF > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runner_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "runner_crash", "name": "verifier_exit", "passed": false, "detail": "verify_hidden.py exited with rc=${RC} without writing outputs"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
