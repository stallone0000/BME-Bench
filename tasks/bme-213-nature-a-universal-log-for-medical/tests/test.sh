#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme213-verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat <<EOF > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_runtime", "name": "grader_execution", "status": "fail", "detail": "verify.py exited with rc=$rc without outputs"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
